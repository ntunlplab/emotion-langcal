# CODE REVIEW: PASSED - 2026-06-23
# Verified: Categories 2 (multi-GPU), 6 (file I/O incl. transient NFS tokenizer-read retry)
"""Model + tokenizer loader with multi-GPU device_map for causal LMs."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any, Tuple

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


# Approximate VRAM needed in bf16/fp16 (2 bytes per parameter plus ~20% headroom),
# keyed by size tag. Gemma-4 "E" models carry large embedding tables on top of their
# effective parameter count, so they get their own entries.
_VRAM_ESTIMATE_GB = {
    "E2B": 8.0,
    "E4B": 14.0,
}
_GB_PER_BILLION_PARAMS = 2.4

# Files a tokenizer needs; used to fetch a Hub tokenizer without any weights.
_TOKENIZER_FILE_PATTERNS = [
    "tokenizer*", "special_tokens_map.json", "*.model", "tekken.json",
    "vocab.json", "merges.txt", "chat_template*", "config.json",
    "generation_config.json", "processor_config.json", "preprocessor_config.json",
]


def resolve_model_dtype(name: str) -> torch.dtype:
    """Resolve the two model precisions supported by the experiment CLI."""
    dtypes = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    try:
        return dtypes[name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported model dtype {name!r}; choose one of {sorted(dtypes)}"
        ) from exc


def _rough_size_tag(model_id: str) -> str:
    """Parameter-count tag parsed from the checkpoint name, e.g. '1.7B', '14B', 'E4B'.

    Only the basename is parsed, and the number must stand alone between separators,
    so 'Qwen3-1.7B' is 1.7B (not 7B) and 'Ministral-3-14B-...' is 14B (not 4B).
    """
    name = Path(str(model_id)).name.lower()
    m = re.search(r"(?:^|[^a-z0-9.])e(\d+)b(?![a-z0-9])", name)
    if m:
        return f"E{m.group(1)}B"
    m = re.search(r"(?:^|[^a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z0-9])", name)
    if m:
        return f"{m.group(1)}B"
    return "unknown"


def _vram_estimate_gb(tag: str) -> float | None:
    if tag in _VRAM_ESTIMATE_GB:
        return _VRAM_ESTIMATE_GB[tag]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)B", tag)
    if not m:
        return None
    return max(2.0, round(float(m.group(1)) * _GB_PER_BILLION_PARAMS, 1))


def _get_nested_attr(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def get_hidden_size(model) -> int:
    """Return text hidden size for plain or conditional-generation wrappers."""
    for path in (
        "config.hidden_size",
        "config.text_config.hidden_size",
        "config.language_config.hidden_size",
    ):
        value = _get_nested_attr(model, path)
        if value is not None:
            return int(value)
    raise AttributeError("Could not find hidden_size on model.config or nested text/language config")


def _as_torch_device(device: Any) -> torch.device | None:
    if device is None:
        return None
    try:
        return torch.device(device)
    except (RuntimeError, TypeError):
        return None


def get_model_input_device(model) -> torch.device:
    """Return the device where token inputs should live for HF/Accelerate models."""
    get_embeddings = getattr(model, "get_input_embeddings", None)
    embeddings = get_embeddings() if callable(get_embeddings) else None
    if embeddings is not None:
        hook_device = _as_torch_device(getattr(getattr(embeddings, "_hf_hook", None), "execution_device", None))
        if hook_device is not None:
            return hook_device

        weight = getattr(embeddings, "weight", None)
        if weight is not None and getattr(weight, "device", None) is not None and weight.device.type != "meta":
            return weight.device

    model_device = _as_torch_device(getattr(model, "device", None))
    if model_device is not None:
        return model_device

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_decoder_layers(model):
    """Find the decoder layer ModuleList across common HF wrapper layouts."""
    candidate_paths = (
        "model.layers",
        "model.language_model.layers",
        "model.language_model.model.layers",
        "language_model.layers",
        "language_model.model.layers",
        "model.text_model.layers",
        "text_model.layers",
        "model.decoder.layers",
        "decoder.layers",
    )
    for path in candidate_paths:
        layers = _get_nested_attr(model, path)
        if layers is not None and hasattr(layers, "__len__") and len(layers) > 0:
            return layers, path

    # Multimodal wrappers (Gemma-4, Mistral-3) also hold encoder stacks named
    # `layers` (audio_tower, vision_tower), so the fallback must never return one.
    non_decoder = ("audio_tower", "visual", "vision")
    for name, module in model.named_modules():
        if any(part in name for part in non_decoder):
            continue
        if name.endswith("layers") and isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            return module, name

    raise AttributeError(
        "Could not locate decoder layers. Tried common paths such as "
        "model.layers, model.language_model.layers, and language_model.model.layers."
    )


class ModelLoader:
    """Load a causal LM with device_map='auto' and return (model, tokenizer)."""

    def __init__(
        self,
        model_id: str,
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = False,
    ):
        self.model_id = model_id
        self.dtype = dtype
        self.trust_remote_code = bool(trust_remote_code)
        self._tokenizer_tempdir: str | None = None
        self._config_cache: dict[str, Any] | None = None

    def _is_local_dir(self) -> bool:
        return Path(self.model_id).is_dir()

    def _hub_file(self, filename: str) -> Path | None:
        """Path of one small file of a Hub checkpoint (downloaded or cached), or None."""
        try:
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(self.model_id, filename))
        except Exception as exc:  # noqa: BLE001 - missing file, offline, gated repo
            logger.debug("Could not fetch %s for %s: %s", filename, self.model_id, exc)
            return None

    def _config_dict(self) -> dict[str, Any]:
        """config.json of the checkpoint, for a local directory or a Hub ID."""
        if self._config_cache is not None:
            return self._config_cache
        if self._is_local_dir():
            cfg_path = Path(self.model_id) / "config.json"
            cfg_path = cfg_path if cfg_path.exists() else None
        else:
            cfg_path = self._hub_file("config.json")
        if cfg_path is None:
            self._config_cache = {}
        else:
            with open(cfg_path, "r", encoding="utf-8") as f:
                self._config_cache = json.load(f)
        return self._config_cache

    def _config_model_type(self) -> str | None:
        return self._config_dict().get("model_type")

    def _config_architectures(self) -> list[str]:
        architectures = self._config_dict().get("architectures") or []
        return [str(name) for name in architectures if name]

    @staticmethod
    def _transformers_version() -> str:
        try:
            return metadata.version("transformers")
        except metadata.PackageNotFoundError:
            return "unknown"

    def _check_transformers_support(self) -> None:
        """Fail early with an actionable message for newly unsupported architectures."""
        try:
            AutoConfig.from_pretrained(
                self.model_id,
                trust_remote_code=self.trust_remote_code,
            )
        except ValueError as exc:
            msg = str(exc)
            model_type = self._config_model_type()
            if model_type and "does not recognize this architecture" in msg:
                version = self._transformers_version()
                raise RuntimeError(
                    f"Transformers {version} does not recognize model_type='{model_type}' "
                    f"for {self.model_id}. Gemma 4 and Ministral 3 require a very recent "
                    "Transformers build. Update the environment with:\n\n"
                    "  python -m pip uninstall -y transformers\n"
                    "  python -m pip install --upgrade "
                    "'git+https://github.com/huggingface/transformers.git'\n"
                    "  python -m pip install -r requirements.txt\n"
                ) from exc
            raise

    @staticmethod
    def _special_token_key(token: str, index: int) -> str:
        stripped = token.strip("<>| ")
        if stripped:
            return f"{stripped.replace('-', '_')}_token"
        return f"extra_token_{index}"

    def _tokenizer_model_id(self) -> str:
        """Return a tokenizer path, patching legacy Gemma 4 tokenizer config if needed.

        Gemma-4 checkpoints list `extra_special_tokens` as a list, which some
        Transformers builds reject. The list is rewritten as a dict in a temporary
        directory that links the other checkpoint files. For a Hub ID the tokenizer
        files (no weights) are fetched into the Hub cache first.
        """
        if self._is_local_dir():
            model_path = Path(self.model_id)
            tok_cfg_path = model_path / "tokenizer_config.json"
            if not tok_cfg_path.exists():
                return self.model_id
        else:
            tok_cfg_path = self._hub_file("tokenizer_config.json")
            if tok_cfg_path is None:
                return self.model_id

        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)

        extra = tok_cfg.get("extra_special_tokens")
        if not isinstance(extra, list):
            return self.model_id

        if not self._is_local_dir():
            from huggingface_hub import snapshot_download
            model_path = Path(snapshot_download(self.model_id, allow_patterns=_TOKENIZER_FILE_PATTERNS))

        patched_extra = {
            self._special_token_key(str(token), idx): token
            for idx, token in enumerate(extra)
        }
        tok_cfg["extra_special_tokens"] = patched_extra

        tmpdir = Path(tempfile.mkdtemp(prefix=f"{Path(self.model_id).name}_tokenizer_"))
        for child in model_path.iterdir():
            target = tmpdir / child.name
            if child.name == "tokenizer_config.json":
                continue
            try:
                os.symlink(child, target, target_is_directory=child.is_dir())
            except OSError:
                if child.is_dir():
                    shutil.copytree(child, target)
                else:
                    shutil.copy2(child, target)

        with open(tmpdir / "tokenizer_config.json", "w", encoding="utf-8") as f:
            json.dump(tok_cfg, f, ensure_ascii=False, indent=2)

        self._tokenizer_tempdir = str(tmpdir)
        logger.info(
            "Patched tokenizer_config extra_special_tokens list -> dict for %s via %s",
            self.model_id,
            tmpdir,
        )
        return str(tmpdir)

    def _model_class(self):
        """Return the HF model class that matches the checkpoint architecture."""
        architectures = self._config_architectures()
        conditional_generation_architectures = {
            "Gemma4ForConditionalGeneration",
            "Gemma4UnifiedForConditionalGeneration",
            "Mistral3ForConditionalGeneration",
        }
        for architecture in architectures:
            if architecture not in conditional_generation_architectures:
                continue
            try:
                model_cls = getattr(transformers, architecture)
            except AttributeError as exc:
                version = self._transformers_version()
                raise RuntimeError(
                    f"{self.model_id} declares architecture={architecture}, but "
                    f"Transformers {version} does not expose that class. Update "
                    "Transformers from the pinned requirements before rerunning."
                ) from exc
            logger.info("Using %s because config.json declares architectures=%s", architecture, architectures)
            return model_cls
        return AutoModelForCausalLM

    def _check_vram(self) -> None:
        required_gb = _vram_estimate_gb(_rough_size_tag(self.model_id))
        if required_gb is None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA is not available, but {self.model_id} needs ~{required_gb:.0f} GB of GPU memory."
            )
        total_gb = sum(
            torch.cuda.get_device_properties(i).total_memory
            for i in range(torch.cuda.device_count())
        ) / (1024 ** 3)
        if total_gb < required_gb:
            raise RuntimeError(
                f"Insufficient GPU memory for {self.model_id}: "
                f"have {total_gb:.1f} GB across {torch.cuda.device_count()} devices, "
                f"need ~{required_gb:.0f} GB. Reduce model scale or add GPUs."
            )
        logger.info(
            "VRAM check passed for %s: %.1f GB available, ~%.0f GB required.",
            self.model_id, total_gb, required_gb,
        )

    def _load_tokenizer(self):
        """Pick the right tokenizer class for the checkpoint.

        Ministral 3 ships a tekken/mistral-common tokenizer. AutoTokenizer falls back to
        LlamaTokenizer with an "incorrect regex pattern" warning, which mis-tokenizes the
        Mistral special-token grammar. Use MistralCommonBackend for those checkpoints.
        Other models (Llama / Qwen / Gemma) keep the existing AutoTokenizer path.
        """
        tokenizer_model_id = self._tokenizer_model_id()
        if self._config_model_type() == "mistral3":
            try:
                from transformers import MistralCommonBackend
            except ImportError as exc:
                raise RuntimeError(
                    f"{self.model_id} requires MistralCommonBackend, which is missing in "
                    f"Transformers {self._transformers_version()}. Use Transformers >= 5.6 "
                    "with mistral-common installed (see requirements.txt)."
                ) from exc
            logger.info("Using MistralCommonBackend tokenizer for %s", self.model_id)
            return self._load_tokenizer_with_retry(
                lambda: MistralCommonBackend.from_pretrained(tokenizer_model_id)
            )
        return self._load_tokenizer_with_retry(
            lambda: AutoTokenizer.from_pretrained(
                tokenizer_model_id,
                use_fast=True,
                trust_remote_code=self.trust_remote_code,
            )
        )

    @staticmethod
    def _load_tokenizer_with_retry(load_fn, attempts: int = 5, backoff_seconds: float = 3.0):
        """Retry tokenizer load on transient NFS read failures.

        Large tokenizer.json files (tens of MB for Gemma-4) intermittently come back
        truncated when read over NFS under load, surfacing as a JSONDecodeError mid-file.
        The read is non-deterministic, so a short backoff + retry clears it. Mirrors the
        write-side resilience of safe_save_array_to_nfs.
        """
        import time

        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return load_fn()
            except (json.JSONDecodeError, ValueError, OSError) as exc:
                last_exc = exc
                if attempt == attempts:
                    break
                logger.warning(
                    "Tokenizer load attempt %d/%d failed (%s: %s); retrying in %.1fs",
                    attempt, attempts, type(exc).__name__, exc, backoff_seconds,
                )
                time.sleep(backoff_seconds)
        raise RuntimeError(
            f"Tokenizer load failed after {attempts} attempts (likely a transient NFS "
            f"read truncation of tokenizer.json): {last_exc}"
        ) from last_exc

    def load(self) -> Tuple[Any, AutoTokenizer]:
        self._check_vram()
        self._check_transformers_support()
        logger.info("Loading tokenizer for %s", self.model_id)
        tokenizer = self._load_tokenizer()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        logger.info(
            "Loading model %s (dtype=%s, device_map=auto, trust_remote_code=%s)",
            self.model_id, self.dtype, self.trust_remote_code,
        )
        model_cls = self._model_class()
        model = model_cls.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=self.trust_remote_code,
        )
        model.eval()

        # Log device map and memory usage per device.
        if hasattr(model, "hf_device_map"):
            logger.info("hf_device_map: %s", model.hf_device_map)
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                alloc_gb = torch.cuda.memory_allocated(i) / (1024 ** 3)
                reserved_gb = torch.cuda.memory_reserved(i) / (1024 ** 3)
                logger.info(
                    "GPU %d: %.2f GB allocated, %.2f GB reserved", i, alloc_gb, reserved_gb
                )

        return model, tokenizer

    @staticmethod
    def get_target_layer(config: dict) -> int:
        """Return int(n_layers * target_layer_fraction) from a per-scale config dict."""
        n_layers = int(config["n_layers"])
        frac = float(config["target_layer_fraction"])
        target = int(n_layers * frac)
        return max(0, min(target, n_layers - 1))
