# CODE REVIEW: PASSED - 2026-04-21
# Verified: Categories 6 (file I/O)
# UPDATED 2026-06-19: added load_split_activations_with_topics (Category 6 file
#   I/O; mirrors load_activations_with_splits, pending GPU verify).
"""Shared helpers for scripts: config, paths, seeding, logging."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

from . import CONFIG_DIR, DATA_DIR, OUTPUTS_DIR, PROJECT_ROOT


logger = logging.getLogger(__name__)


MODEL_METADATA_KEYS = {
    "n_layers",
    "hidden_dim",
    "target_layer_fraction",
    "dtype",
    "trust_remote_code",
    "chat_template_kwargs",
    "generation",
}


def supports_chat_template(tokenizer) -> bool:
    """Whether the tokenizer's apply_chat_template will produce a real chat-formatted prompt.

    HF tokenizers expose templates via the `chat_template` attribute. MistralCommonBackend
    (used for Ministral 3) ships templates inside mistral-common instead, so the attribute
    is None even though apply_chat_template works.
    """
    if getattr(tokenizer, "chat_template", None):
        return True
    return tokenizer.__class__.__name__ == "MistralCommonBackend"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_models_config() -> dict:
    with open(CONFIG_DIR / "models.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_emotions_config() -> dict:
    with open(CONFIG_DIR / "emotions.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_languages_config() -> dict:
    with open(CONFIG_DIR / "languages.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


SUPPORTED_LANGUAGES = (
    "en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar",
    "it", "nl", "sw", "yo", "ps",
)


def resolve_language_cfg(language: str) -> dict:
    """Return the language block from languages.yaml; raise on unknown language."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unknown language '{language}' (expected one of {SUPPORTED_LANGUAGES})"
        )
    cfg = load_languages_config()
    blocks = cfg.get("languages", {})
    if language not in blocks:
        raise ValueError(
            f"languages.yaml has no '{language}' block; available: {sorted(blocks)}"
        )
    return blocks[language]


def resolve_emotions(kind: str) -> List[str]:
    """Resolve an emotion-set name or comma-separated custom emotion list."""
    kind = kind.strip()
    cfg = load_emotions_config()
    if kind == "core20":
        return list(cfg["core_20"])
    if kind == "core20_neutral":
        # core_20 plus a 21st "neutral" baseline class (emotionless stories over
        # the same topics). Kept separate from core_20 so the Jeong (2026)
        # comparison set stays exactly 20.
        return list(cfg["core_20"]) + ["neutral"]
    if kind == "extended60":
        return list(cfg["core_20"]) + list(cfg["extended_40"])

    emotions = [part.strip() for part in kind.split(",") if part.strip()]
    if emotions:
        known = set(cfg["core_20"]) | set(cfg["extended_40"]) | {"neutral"}
        unknown = [emotion for emotion in emotions if emotion not in known]
        if unknown:
            raise ValueError(
                f"Unknown emotion(s) {unknown}; expected core20, extended60, "
                "or emotions listed in config/emotions.yaml"
            )
        deduped = list(dict.fromkeys(emotions))
        return deduped
    raise ValueError(
        f"Unknown emotion set '{kind}' (expected core20, extended60, or a comma-separated list)"
    )


def get_model_families() -> List[str]:
    cfg = load_models_config()
    if "model_families" in cfg:
        return list(cfg["model_families"].keys())
    # Backward-compatible fallback for the original single-family config.
    if "models" in cfg:
        return ["llama"]
    raise ValueError("models.yaml must define either 'model_families' or 'models'")


def get_model_scales(family: str = "llama") -> List[str]:
    cfg = load_models_config()
    if "model_families" in cfg:
        if family not in cfg["model_families"]:
            raise ValueError(
                f"Unknown model family '{family}' (expected one of {sorted(cfg['model_families'])})"
            )
        return list(cfg["model_families"][family].keys())
    if family != "llama":
        raise ValueError("This models.yaml uses the legacy single-family layout; only family='llama' is available")
    return list(cfg["models"].keys())


def get_model_variants(family: str, scale: str) -> List[str]:
    """Return configured variant keys for one family/scale."""
    cfg = load_models_config()
    if "model_families" in cfg:
        models = cfg["model_families"].get(family)
        if models is None:
            raise ValueError(f"Unknown model family '{family}' (expected one of {sorted(cfg['model_families'])})")
    else:
        if family != "llama":
            raise ValueError("This models.yaml uses the legacy single-family layout; only family='llama' is available")
        models = cfg["models"]

    if scale not in models:
        raise ValueError(
            f"Unknown scale '{scale}' for family '{family}' (expected one of {sorted(models)})"
        )

    per_scale = models[scale]
    variants = [
        key for key, value in per_scale.items()
        if key not in MODEL_METADATA_KEYS and isinstance(value, str)
    ]
    preferred = {"instruct": 0, "base": 1, "reasoning": 2}
    return sorted(variants, key=lambda v: (preferred.get(v, 99), v))


def iter_model_specs(families: List[str] | None = None) -> List[tuple[str, str, str]]:
    """Return configured (family, scale, variant) triples."""
    selected_families = families or get_model_families()
    specs: List[tuple[str, str, str]] = []
    for family in selected_families:
        for scale in get_model_scales(family):
            for variant in get_model_variants(family, scale):
                specs.append((family, scale, variant))
    return specs


def resolve_model_id(scale: str, variant: str, family: str = "llama") -> dict:
    """Return the per-model config dict with the chosen variant's HF id under 'hf_id'."""
    cfg = load_models_config()
    if "model_families" in cfg:
        families = cfg["model_families"]
        if family not in families:
            raise ValueError(f"Unknown model family '{family}' (expected one of {sorted(families)})")
        models = families[family]
    else:
        if family != "llama":
            raise ValueError("This models.yaml uses the legacy single-family layout; only family='llama' is available")
        models = cfg["models"]

    if scale not in models:
        raise ValueError(
            f"Unknown scale '{scale}' for family '{family}' (expected one of {sorted(models)})"
        )
    variants = get_model_variants(family, scale)
    if variant not in variants:
        raise ValueError(
            f"Unknown variant '{variant}' for {family}/{scale} (expected one of {variants})"
        )
    per_scale = dict(models[scale])
    per_scale["hf_id"] = per_scale[variant]
    per_scale["variant"] = variant
    per_scale["scale"] = scale
    per_scale["family"] = family
    return per_scale


def short_model_tag(model_id: str) -> str:
    return model_id.split("/")[-1]


def language_root(language: str) -> Path:
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unknown language '{language}' (expected one of {SUPPORTED_LANGUAGES})"
        )
    return OUTPUTS_DIR / language


def stories_path(language: str = "en") -> Path:
    # Stories are produced by a shared NVIDIA NIM model (see config/models.yaml `api:`)
    # and consumed by every downstream local model, so the path no longer carries a
    # model tag. Per-model artifacts (activations, vectors) still live under their
    # own subdirs.
    p = language_root(language) / "stories"
    p.mkdir(parents=True, exist_ok=True)
    return p / "stories.jsonl"


def story_split_path(language: str = "en", split: str = "train") -> Path:
    if split not in {"train", "valid"}:
        raise ValueError("split must be 'train' or 'valid'")
    p = language_root(language) / "stories"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{split}_stories.jsonl"


def legacy_stories_path(language: str = "en") -> Path:
    p = language_root(language) / "stories"
    p.mkdir(parents=True, exist_ok=True)
    return p / "stories.json"


def activations_dir(model_id: str, language: str = "en") -> Path:
    p = language_root(language) / "activations" / short_model_tag(model_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sanitize_artifact_suffix(suffix: str | None) -> str | None:
    """Return a filesystem-safe optional suffix for artifact filenames."""
    if suffix is None:
        return None
    cleaned = str(suffix).strip()
    if not cleaned:
        return None
    return (
        cleaned
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )


SUPPORTED_ACTIVATION_SPLITS = ("train", "valid")


# Persistent staging directory for safe_save_array_to_nfs.
# /tmp can be cleared on reboot and tempfile.mkstemp paths are noisy. We use a
# stable directory so the file survives process kills and so a partially-copied
# destination on NFS can be resumed by `rsync --inplace --partial` from this
# canonical location. Override via env var EMOTION_STAGING_DIR.
DEFAULT_STAGING_DIR = os.environ.get(
    "EMOTION_STAGING_DIR", "/tmp/langcal_staging",
)
# Back-compat alias used by older callers.
DEFAULT_LOCAL_TMP_DIR = DEFAULT_STAGING_DIR


def _staging_path_for(target_path: Path, staging_dir: Path) -> Path:
    """Deterministic staging filename: <target.name>.<short_hash>.staging.

    Includes a short hash of the full target path so two different targets with
    the same basename (e.g. activations.train.npy in two different model dirs)
    don't collide in the flat staging directory.
    """
    import hashlib
    h = hashlib.sha1(str(target_path).encode("utf-8")).hexdigest()[:10]
    return staging_dir / f"{target_path.name}.{h}.staging"


def _rsync_resumable_copy(
    src: Path, dst: Path, *, timeout_seconds: int, log: logging.Logger,
) -> None:
    """Copy src→dst using rsync --inplace --partial.

    Raises subprocess.CalledProcessError or OSError on failure. Re-invocations
    resume from the partial dst produced by the previous failed attempt, so
    each retry only has to push the bytes that didn't make it the last time.
    """
    import subprocess
    cmd = [
        "rsync",
        "--inplace",                # write directly to dst, not via temp-and-rename
        "--partial",                # keep dst on transfer failure so next call resumes
        "--append-verify",          # only send bytes past dst's current size; verify prefix
        f"--timeout={timeout_seconds}",  # rsync I/O timeout (seconds)
        "--no-perms",               # don't try to copy permissions across filesystems
        "--no-owner", "--no-group",
        str(src), str(dst),
    ]
    log.info("rsync %s %s", src, dst)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise OSError(
            f"rsync exit {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )


def _shutil_copy_fallback(src: Path, dst: Path, *, log: logging.Logger) -> None:
    """Plain copy when rsync isn't on PATH. No resume support."""
    import shutil
    log.info("shutil.copyfile (no resume) %s %s", src, dst)
    shutil.copyfile(str(src), str(dst))


def safe_save_array_to_nfs(
    target_path,
    arr,
    *,
    staging_dir: str | os.PathLike | None = None,
    max_copy_retries: int = 5,
    retry_backoff_seconds: float = 5.0,
    rsync_timeout_seconds: int = 120,
    logger_obj: logging.Logger | None = None,
    # back-compat: older code passes local_tmp_dir
    local_tmp_dir: str | os.PathLike | None = None,
) -> None:
    """Save a numpy array to NFS via a persistent local stage + resumable rsync.

    Strategy:
      1. ``np.save`` to a deterministic staging path on local disk
         (``<EMOTION_STAGING_DIR>/<dst.name>.<hash>.staging``).
      2. mmap-load the staging file to verify shape/dtype/size.
      3. Copy staging → ``target_path`` using ``rsync --inplace --partial
         --append-verify`` so retries resume from the partial NFS file (huge
         deal when NFS is slow/flaky and shutil.copyfile would otherwise have
         to restart the multi-GB transfer from byte 0 every time).
      4. After each copy, mmap-load the NFS file to confirm it's complete.
      5. On failure, exponential-backoff retry up to ``max_copy_retries``.
      6. On full exhaustion, **keep** the staging file at its persistent path
         and raise IOError with the manual-recovery rsync command.

    On success the staging file is deleted.

    Why persistent staging instead of tempfile? If the process is killed
    (SIGTERM/SIGKILL) Python's finally/atexit may not run. With a stable named
    file, the GPU work is recoverable across kills.
    """
    import shutil
    import time
    import numpy as _np

    log = logger_obj or logger
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    staging_root = staging_dir if staging_dir is not None else (
        local_tmp_dir if local_tmp_dir is not None else DEFAULT_STAGING_DIR
    )
    staging_root = Path(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_path = _staging_path_for(target_path, staging_root)

    have_rsync = shutil.which("rsync") is not None

    # ---- 1. local write to staging ----
    if stage_path.exists():
        # Old staging from a previous failed run — start clean
        log.info("Removing stale staging file %s", stage_path)
        try:
            stage_path.unlink()
        except OSError:
            pass
    # np.save auto-appends ".npy" if the path doesn't end with it; pass a file
    # handle so the staging filename is preserved exactly.
    with open(stage_path, "wb") as _f:
        _np.save(_f, arr)
    local_size = stage_path.stat().st_size
    loaded = _np.load(stage_path, mmap_mode="r")
    if loaded.shape != arr.shape or loaded.dtype != arr.dtype:
        raise IOError(
            f"Local save verify failed for {stage_path}: "
            f"shape {loaded.shape} vs {arr.shape}, dtype {loaded.dtype} vs {arr.dtype}"
        )
    del loaded
    log.info(
        "Staged %s bytes at %s; copying to NFS target %s (rsync=%s)",
        f"{local_size:,}", stage_path, target_path, have_rsync,
    )

    # ---- 2. copy with retries ----
    # A file already at the target comes from an earlier run, not from a failed
    # attempt of this call. rsync --append-verify skips a destination that is at
    # least as long as the source, so a stale array of the same shape would
    # survive the copy and pass every check below. Remove it first; the resume
    # logic then only ever continues partial copies made by this call.
    if target_path.exists():
        log.info("Replacing existing %s", target_path)
        target_path.unlink()
    last_err: Exception | None = None
    keep_stage = False
    try:
        for attempt in range(1, max_copy_retries + 1):
            try:
                if have_rsync:
                    _rsync_resumable_copy(
                        stage_path, target_path,
                        timeout_seconds=rsync_timeout_seconds, log=log,
                    )
                else:
                    _shutil_copy_fallback(stage_path, target_path, log=log)
                target_size = target_path.stat().st_size
                if target_size != local_size:
                    raise IOError(
                        f"NFS size mismatch after copy: {target_size} vs local {local_size}"
                    )
                loaded_nfs = _np.load(target_path, mmap_mode="r")
                if loaded_nfs.shape != arr.shape or loaded_nfs.dtype != arr.dtype:
                    raise IOError(
                        f"NFS verify failed: shape {loaded_nfs.shape} vs {arr.shape}"
                    )
                del loaded_nfs
                log.info(
                    "Saved (NFS-verified): %s (attempt %d/%d)",
                    target_path, attempt, max_copy_retries,
                )
                return
            except (OSError, IOError, ValueError) as exc:
                last_err = exc
                partial_size = (
                    target_path.stat().st_size if target_path.exists() else 0
                )
                log.warning(
                    "NFS copy attempt %d/%d failed for %s: %s: %s "
                    "(partial dst size: %s / %s bytes)",
                    attempt, max_copy_retries, target_path,
                    type(exc).__name__, exc,
                    f"{partial_size:,}", f"{local_size:,}",
                )
                # Don't delete the partial dst — rsync --partial will resume from it.
                if attempt < max_copy_retries:
                    sleep_for = retry_backoff_seconds * (2 ** (attempt - 1))
                    log.warning("  retrying in %.0fs (rsync will resume)...", sleep_for)
                    time.sleep(sleep_for)

        # ---- 3. all retries exhausted: keep staging, surface clear recovery cmd ----
        keep_stage = True
        recover_cmd = (
            f"rsync --inplace --partial --append-verify --timeout={rsync_timeout_seconds} "
            f"{stage_path} {target_path}"
        ) if have_rsync else f"cp {stage_path} {target_path}"
        raise IOError(
            f"NFS copy to {target_path} failed after {max_copy_retries} attempts "
            f"(last error: {type(last_err).__name__}: {last_err}). "
            f"Staging file preserved at {stage_path}. "
            f"Recover later when NFS is healthy:\n  {recover_cmd}"
        )
    finally:
        if not keep_stage and stage_path.exists():
            try:
                stage_path.unlink()
            except OSError:
                pass


def is_npy_file_valid(path) -> bool:
    """Return True iff `path` is a complete .npy that can be mmap-loaded.

    A truncated `np.save` leaves the header on disk but only part of the data,
    so `np.load(path)` blows up with `ValueError: mmap length is greater than
    file size`. Use this to fail loudly before downstream consumers crash.
    """
    import numpy as _np
    try:
        arr = _np.load(path, mmap_mode="r")
        del arr
        return True
    except Exception:
        return False


def activation_artifact_name(
    stem: str,
    *,
    split: str | None = None,
    suffix: str | None = None,
    ext: str = "npy",
) -> str:
    """Compose a split- and suffix-aware artifact filename.

    Layout:
      stem.<split>.<suffix>.ext   (both)
      stem.<split>.ext            (split only)
      stem.<suffix>.ext           (suffix only — legacy)
      stem.ext                    (neither)
    """
    parts: List[str] = [stem]
    if split:
        parts.append(split)
    if suffix:
        parts.append(suffix)
    parts.append(ext)
    return ".".join(parts)


def load_activations_with_splits(
    model_id: str,
    language: str = "en",
    *,
    splits: tuple[str, ...] = SUPPORTED_ACTIVATION_SPLITS,
    activation_suffix: str | None = None,
) -> dict:
    """Load activation artifacts, preferring split-aware files with legacy fallback.

    Returns a dict with keys:
      activations: np.ndarray (n_total, n_layers, hidden_dim)
      labels:      list[str]  length n_total, aligned to activations rows
      texts:       list[str]  length n_total or [] if texts file missing
      ids:         list[str]  length n_total or [] if ids file missing
      neutral:     np.ndarray (n_neutral, n_layers, hidden_dim)
      split_membership: list[str] length n_total — split tag per row, or [] for legacy single-file layout
      sources:     dict mapping each split tag (or "legacy") to its activations path
      layout:      "splits" | "legacy"

    Raises FileNotFoundError if neither layout is available.
    """
    import numpy as _np  # local import keeps `common` import-cost low

    suffix = sanitize_artifact_suffix(activation_suffix)
    act_dir = activations_dir(model_id, language)

    def _path(stem: str, split: str | None, ext: str) -> Path:
        return act_dir / activation_artifact_name(stem, split=split, suffix=suffix, ext=ext)

    # ---- prefer split-aware layout ----
    split_paths = {s: _path("activations", s, "npy") for s in splits}
    splits_present = [s for s, p in split_paths.items() if p.exists()]
    if splits_present:
        ordered = [s for s in splits if s in splits_present]
        acts_list, labels_list, texts_list, ids_list, membership = [], [], [], [], []
        sources: Dict[str, str] = {}
        for s in ordered:
            sources[s] = str(split_paths[s])
            if not is_npy_file_valid(split_paths[s]):
                raise IOError(
                    f"Activations file is truncated/corrupt (likely from a failed "
                    f"NFS write): {split_paths[s]}. Delete it and re-run "
                    f"scripts/02_extract_activations.py for this combo."
                )
            acts_list.append(_np.load(split_paths[s]))
            with open(_path("labels", s, "json"), "r", encoding="utf-8") as f:
                lab = json.load(f)
            labels_list.extend(lab)
            membership.extend([s] * len(lab))
            texts_p = _path("texts", s, "json")
            if texts_p.exists():
                with open(texts_p, "r", encoding="utf-8") as f:
                    texts_list.extend(json.load(f))
            ids_p = _path("ids", s, "json")
            if ids_p.exists():
                with open(ids_p, "r", encoding="utf-8") as f:
                    ids_list.extend(json.load(f))
        activations = _np.concatenate(acts_list, axis=0) if len(acts_list) > 1 else acts_list[0]
        if len(labels_list) != activations.shape[0]:
            raise ValueError(
                f"Concat labels length {len(labels_list)} != activations rows {activations.shape[0]}"
            )
        # Neutral is split-independent — it's loaded from the single neutral file.
        neutral_path = _path("neutral", None, "npy")
        if not neutral_path.exists():
            raise FileNotFoundError(f"Missing neutral activations: {neutral_path}")
        neutral = _np.load(neutral_path)
        return {
            "activations": activations,
            "labels": labels_list,
            "texts": texts_list,
            "ids": ids_list,
            "neutral": neutral,
            "split_membership": membership,
            "sources": sources,
            "layout": "splits",
        }

    # ---- legacy single-file layout ----
    legacy_act = _path("activations", None, "npy")
    legacy_labels = _path("labels", None, "json")
    legacy_neutral = _path("neutral", None, "npy")
    if not legacy_act.exists() or not legacy_labels.exists():
        raise FileNotFoundError(
            f"No split-aware files at {act_dir} (looked for {[str(p) for p in split_paths.values()]}) "
            f"and no legacy {legacy_act.name} / {legacy_labels.name}. Run script 02 first."
        )
    if not is_npy_file_valid(legacy_act):
        raise IOError(
            f"Legacy activations file is truncated/corrupt: {legacy_act}. "
            f"Delete it and re-run scripts/02_extract_activations.py."
        )
    activations = _np.load(legacy_act)
    with open(legacy_labels, "r", encoding="utf-8") as f:
        labels = json.load(f)
    texts: List[str] = []
    legacy_texts = _path("texts", None, "json")
    if legacy_texts.exists():
        with open(legacy_texts, "r", encoding="utf-8") as f:
            texts = json.load(f)
    if not legacy_neutral.exists():
        raise FileNotFoundError(f"Missing neutral activations: {legacy_neutral}")
    neutral = _np.load(legacy_neutral)
    return {
        "activations": activations,
        "labels": labels,
        "texts": texts,
        "ids": [],
        "neutral": neutral,
        "split_membership": [],
        "sources": {"legacy": str(legacy_act)},
        "layout": "legacy",
    }


def load_split_activations_with_topics(
    model_id: str,
    language: str = "en",
    *,
    splits: tuple[str, ...] = SUPPORTED_ACTIVATION_SPLITS,
    activation_suffix: str | None = None,
) -> dict:
    """Load split-aware activations together with per-row topic labels.

    Like `load_activations_with_splits`, but (a) also loads the
    ``topics.<split>.json`` artifact written by script 02, and (b) does NOT
    require a ``neutral.npy`` file — in the follow-up pipeline the neutral
    baseline is simply the rows whose label == "neutral" inside the activation
    array (topic-aligned), so no separate neutral file exists.

    Returns a dict with keys:
      activations: np.ndarray (n_total, n_layers, hidden_dim)
      labels:      list[str]  length n_total
      topics:      list[str]  length n_total ([] if no topics file present)
      ids:         list[str]  length n_total ([] if no ids file present)
      split_membership: list[str] length n_total — split tag per row
      sources:     dict mapping each split tag (or "legacy") to its activations path
      layout:      "splits" | "legacy"

    Raises FileNotFoundError if no activation files are found.
    """
    import numpy as _np  # local import keeps `common` import-cost low

    suffix = sanitize_artifact_suffix(activation_suffix)
    act_dir = activations_dir(model_id, language)

    def _path(stem: str, split: str | None, ext: str) -> Path:
        return act_dir / activation_artifact_name(stem, split=split, suffix=suffix, ext=ext)

    def _load_json(path: Path) -> list:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ---- prefer split-aware layout ----
    split_paths = {s: _path("activations", s, "npy") for s in splits}
    splits_present = [s for s in splits if split_paths[s].exists()]
    if splits_present:
        acts_list, labels_list, topics_list, ids_list, membership = [], [], [], [], []
        sources: Dict[str, str] = {}
        layer_indices_seen: list | None = None
        for s in splits_present:
            sources[s] = str(split_paths[s])
            if not is_npy_file_valid(split_paths[s]):
                raise IOError(
                    f"Activations file is truncated/corrupt (likely from a failed "
                    f"NFS write): {split_paths[s]}. Delete it and re-run "
                    f"scripts/02_extract_activations.py for this combo."
                )
            acts_list.append(_np.load(split_paths[s]))
            lab = _load_json(_path("labels", s, "json"))
            labels_list.extend(lab)
            membership.extend([s] * len(lab))
            topics_p = _path("topics", s, "json")
            if topics_p.exists():
                topics_list.extend(_load_json(topics_p))
            ids_p = _path("ids", s, "json")
            if ids_p.exists():
                ids_list.extend(_load_json(ids_p))
            meta_p = _path("metadata", s, "json")
            if meta_p.exists():
                with open(meta_p, "r", encoding="utf-8") as f:
                    li = json.load(f).get("layer_indices")
                if li is not None:
                    if layer_indices_seen is None:
                        layer_indices_seen = [int(x) for x in li]
                    elif [int(x) for x in li] != layer_indices_seen:
                        raise ValueError(
                            f"Inconsistent layer_indices across splits for {act_dir}: "
                            f"{layer_indices_seen} vs {list(li)}. Re-extract so all splits match."
                        )
        activations = _np.concatenate(acts_list, axis=0) if len(acts_list) > 1 else acts_list[0]
        if len(labels_list) != activations.shape[0]:
            raise ValueError(
                f"Concat labels length {len(labels_list)} != activations rows {activations.shape[0]}"
            )
        if topics_list and len(topics_list) != activations.shape[0]:
            raise ValueError(
                f"Concat topics length {len(topics_list)} != activations rows {activations.shape[0]}"
            )
        layer_indices = (
            layer_indices_seen if layer_indices_seen is not None
            else list(range(int(activations.shape[1])))
        )
        return {
            "activations": activations,
            "labels": labels_list,
            "topics": topics_list,
            "ids": ids_list,
            "layer_indices": layer_indices,
            "split_membership": membership,
            "sources": sources,
            "layout": "splits",
        }

    # ---- legacy single-file fallback ----
    legacy_act = _path("activations", None, "npy")
    legacy_labels = _path("labels", None, "json")
    if not legacy_act.exists() or not legacy_labels.exists():
        raise FileNotFoundError(
            f"No split-aware activations at {act_dir} "
            f"(looked for {[str(p) for p in split_paths.values()]}) and no legacy "
            f"{legacy_act.name}. Run scripts/02_extract_activations.py first."
        )
    if not is_npy_file_valid(legacy_act):
        raise IOError(
            f"Legacy activations file is truncated/corrupt: {legacy_act}. "
            f"Delete it and re-run scripts/02_extract_activations.py."
        )
    activations = _np.load(legacy_act)
    labels = _load_json(legacy_labels)
    topics: List[str] = []
    legacy_topics = _path("topics", None, "json")
    if legacy_topics.exists():
        topics = _load_json(legacy_topics)
    ids: List[str] = []
    legacy_ids = _path("ids", None, "json")
    if legacy_ids.exists():
        ids = _load_json(legacy_ids)
    layer_indices = list(range(int(activations.shape[1])))
    legacy_meta = _path("metadata", None, "json")
    if legacy_meta.exists():
        with open(legacy_meta, "r", encoding="utf-8") as f:
            li = json.load(f).get("layer_indices")
        if li is not None:
            layer_indices = [int(x) for x in li]
    return {
        "activations": activations,
        "labels": labels,
        "topics": topics,
        "ids": ids,
        "layer_indices": layer_indices,
        "split_membership": [],
        "sources": {"legacy": str(legacy_act)},
        "layout": "legacy",
    }


def vectors_path(model_id: str, language: str = "en", suffix: str | None = None) -> Path:
    p = language_root(language) / "vectors" / short_model_tag(model_id)
    p.mkdir(parents=True, exist_ok=True)
    suffix = sanitize_artifact_suffix(suffix)
    filename = "emotion_vectors.pkl" if suffix is None else f"emotion_vectors.{suffix}.pkl"
    return p / filename


def scores_dir(model_id: str, language: str = "en") -> Path:
    p = language_root(language) / "scores" / short_model_tag(model_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(model_id: str, language: str = "en") -> Path:
    p = language_root(language) / "figures" / short_model_tag(model_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def steering_path(model_id: str, language: str = "en", suffix: str | None = None) -> Path:
    p = language_root(language) / "steering" / short_model_tag(model_id)
    p.mkdir(parents=True, exist_ok=True)
    filename = "steering_results.json" if not suffix else f"steering_results_{suffix}.json"
    return p / filename


def read_text_lines(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_topics(language: str = "en") -> List[str]:
    lang_cfg = resolve_language_cfg(language)
    return read_text_lines(PROJECT_ROOT / lang_cfg["topics_file"])


def load_neutral_prompts(language: str = "en") -> List[str]:
    lang_cfg = resolve_language_cfg(language)
    return read_text_lines(PROJECT_ROOT / lang_cfg["neutral_prompts_file"])


# Very coarse valence tags for legacy validation-plot coloring only.
from .emotion_metadata import EMOTION_METADATA as _EMOTION_METADATA  # noqa: E402

_VALENCE_TO_SIGN = {"positive": 1, "negative": -1, "neutral": 0}
VALENCE_SIGNS: Dict[str, int] = {
    emotion: _VALENCE_TO_SIGN.get(str(meta.get("valence", "neutral")), 0)
    for emotion, meta in _EMOTION_METADATA.items()
}
