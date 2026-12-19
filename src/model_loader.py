# CODE REVIEW: PASSED - 2026-06-23
# Verified: Categories 2 (multi-GPU), 6 (file I/O incl. transient NFS tokenizer-read retry)
"""Model + tokenizer loader with multi-GPU device_map for causal LMs."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any, Tuple

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


# Approximate VRAM needed per model in bf16, plus a 20% headroom margin for KV cache.
_VRAM_ESTIMATE_GB = {
    "0.5B": 2.0,
    "E2B": 8.0,
    "3B": 7.5,
    "E4B": 14.0,
    "4B": 10.0,
    "7B": 17.0,
    "8B": 19.0,
    "12B": 26.0,
    "70B": 170.0,
}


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
    lower = model_id.lower()
    if "0.5b" in lower:
        return "0.5B"
    if "70b" in lower:
        return "70B"
    if "12b" in lower:
        return "12B"
    if "e4b" in lower:
        return "E4B"
    if "e2b" in lower:
        return "E2B"
    if "8b" in lower:
        return "8B"
    if "7b" in lower:
        return "7B"
    if "4b" in lower:
        return "4B"
    if "3b" in lower:
        return "3B"
    return "unknown"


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
        "thinker.model.layers",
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

    # Multimodal wrappers also hold encoder/talker stacks named `layers`
    # (Qwen2.5-Omni: thinker.audio_tower.layers comes before thinker.model.layers
    # in named_modules order), so the fallback must never return one of those.
    non_decoder = ("audio_tower", "visual", "vision", "talker", "token2wav")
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

    def _config_dict(self) -> dict[str, Any]:
        cfg_path = Path(self.model_id) / "config.json"
        if not cfg_path.exists():
            return {}
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)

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
        """Return a tokenizer path, patching legacy Gemma 4 tokenizer config if needed."""
        model_path = Path(self.model_id)
        tok_cfg_path = model_path / "tokenizer_config.json"
        if not tok_cfg_path.exists():
            return self.model_id

        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)

        extra = tok_cfg.get("extra_special_tokens")
        if not isinstance(extra, list):
            return self.model_id

        patched_extra = {
            self._special_token_key(str(token), idx): token
            for idx, token in enumerate(extra)
        }
        tok_cfg["extra_special_tokens"] = patched_extra

        tmpdir = Path(tempfile.mkdtemp(prefix=f"{model_path.name}_tokenizer_", dir="/tmp"))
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
            "Gemma4UnifiedForConditionalGeneration",  # gemma-4-12B-it (gemma4_unified)
            "Mistral3ForConditionalGeneration",
            "Qwen2AudioForConditionalGeneration",  # decoder at language_model.model.layers
        }
        # Checkpoints whose declared class is not the one we want to load.
        # Qwen2.5-Omni: load only the thinker (text LM + audio/vision encoders);
        # the talker and token2wav are speech-output modules the experiments
        # never touch, and AutoModelForCausalLM does not map qwen2_5_omni.
        load_instead = {
            "Qwen2_5OmniModel": "Qwen2_5OmniThinkerForConditionalGeneration",
            "Qwen2_5OmniForConditionalGeneration": "Qwen2_5OmniThinkerForConditionalGeneration",
        }
        for architecture in architectures:
            if architecture in load_instead:
                architecture = load_instead[architecture]
            elif architecture not in conditional_generation_architectures:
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
        tag = _rough_size_tag(self.model_id)
        if tag == "unknown":
            return
        required_gb = _VRAM_ESTIMATE_GB[tag]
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
                    f"Transformers {self._transformers_version()}. Run inside the "
                    "ministral3 conda env (transformers >= 5.6)."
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

        Large tokenizer.json files (~27MB for gemma-4-12B) intermittently come back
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
        # Audio LMs with a non-standard forward (Kimi-Audio, VITA-Audio) get a thin
        # text-side adapter; see src/audio_lm_wrappers.py.
        from .audio_lm_wrappers import load_text_wrapper
        wrapped = load_text_wrapper(self.model_id, self.dtype)
        if wrapped is not None:
            return wrapped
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
