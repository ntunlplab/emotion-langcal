#!/usr/bin/env python
"""Extract per-layer residual-stream activations for stories + neutral prompts.

Produces split-aware artifacts so train/valid stay separate (for linear-probe-
style downstream work) while still combinable for full-set analyses like
emotion-vector PCA.

Default behavior (`--story_split both`): extracts BOTH train and valid splits
in one model load and writes:

    outputs/<lang>/activations/<model_tag>/
        activations.train.npy
        activations.valid.npy
        labels.train.json     labels.valid.json
        texts.train.json      texts.valid.json
        ids.train.json        ids.valid.json
        metadata.train.json   metadata.valid.json
        neutral.npy           # split-independent
        neutral.metadata.json

Backward-compatible modes:
  --story_split train | valid : write only that split.
  --story_split all           : read full stories.jsonl, write legacy unsplit
                                activations.npy / labels.json / texts.json
                                / ids.json / metadata.json (no split tag).

Usage:
    python scripts/02_extract_activations.py --family ministral --scale large --variant instruct --language en
    python scripts/02_extract_activations.py --family qwen --scale medium --variant instruct --story_split both
    python scripts/02_extract_activations.py --family qwen3 --scale 8b --variant instruct --story_split train

Rows labelled "neutral" are dropped from the story files unless --keep_neutral is
given; the topic-matched neutral narratives are extracted separately by
scripts/rq1_rerun/01_extract_neutral_narratives.py. neutral.npy holds the fixed
neutral sentences of data/neutral_prompts*.txt, used only by 03_compute_vectors.py
and the human-text baselines.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src.activation_extractor import ActivationExtractor
from src.common import (
    SUPPORTED_LANGUAGES,
    activation_artifact_name,
    activations_dir,
    get_model_families,
    legacy_stories_path,
    load_models_config,
    load_neutral_prompts,
    resolve_language_cfg,
    resolve_model_id,
    safe_save_array_to_nfs,
    sanitize_artifact_suffix,
    set_seed,
    setup_logging,
    stories_path,
    story_split_path,
)
from src.model_loader import ModelLoader, resolve_model_dtype

logger = logging.getLogger("scripts.02_extract_activations")


STORY_SPLIT_CHOICES = ["train", "valid", "both", "all"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", required=True, choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--limit_per_emotion", type=int, default=None,
                   help="Optional: cap stories per emotion (for quick sanity runs)")
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES),
                   help="Language for stories/neutral prompts/output paths (default: en)")
    p.add_argument("--story_split", default="both", choices=STORY_SPLIT_CHOICES,
                   help=("Which story split(s) to extract. 'both' (default) writes "
                         "activations.train.npy and activations.valid.npy in one run. "
                         "'train' / 'valid' do just that split. 'all' reads stories.jsonl "
                         "and writes the legacy unsplit activations.npy."))
    p.add_argument("--stories_file", default=None,
                   help="Optional explicit story JSONL/JSON path. Overrides --story_split.")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override extraction.batch_size (e.g. lower it to fit a smaller GPU)")
    p.add_argument("--skip_first_n_tokens", type=int, default=None,
                   help="Override language skip_first_n_tokens for story activations.")
    p.add_argument("--neutral_skip_tokens", type=int, default=None,
                   help="Override language neutral_skip_tokens for neutral activations.")
    p.add_argument("--keep_neutral", action="store_true",
                   help=("Keep story rows labelled 'neutral'. By default they are dropped with a "
                         "warning: the emotional activations hold the 20 emotions only, and the "
                         "neutral narratives are extracted by scripts/rq1_rerun/01_extract_neutral_narratives.py."))
    p.add_argument("--skip_neutral", action="store_true",
                   help="Skip neutral activation extraction (e.g. when re-extracting only one split).")
    p.add_argument(
        "--activation_suffix",
        default=None,
        help=(
            "Optional filename suffix for ablations. Use 'auto' to write files like "
            "activations.skip_story50_neutral4.npy."
        ),
    )
    p.add_argument("--model_dtype", default=None, choices=["bfloat16", "float16"],
                   help="Override models.yaml's dtype for this run (e.g. float16 on V100/Turing "
                        "cards, which have no bf16 tensor cores).")
    return p.parse_args()


# ---------- I/O ----------

def load_story_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict):
                    raise ValueError(f"Story row {line_no} in {path} is not an object.")
                rows.append(row)
        return rows

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported story JSON structure in {path}.")
    for emotion, items in payload.items():
        if not isinstance(items, list):
            continue
        for index, row in enumerate(items):
            if not isinstance(row, dict):
                continue
            out = dict(row)
            out.setdefault("emotion", emotion)
            out.setdefault("id", f"{emotion}_{index:06d}")
            rows.append(out)
    return rows


def flatten_stories(
    story_rows: list[dict], limit_per_emotion: int | None,
    drop_labels: tuple[str, ...] = (),
) -> Tuple[List[str], List[str], List[str]]:
    """Return (texts, labels, ids) aligned to the surviving rows."""
    texts: List[str] = []
    labels: List[str] = []
    ids: List[str] = []
    counts: dict[str, int] = {}
    dropped: dict[str, int] = {}
    for index, row in enumerate(story_rows):
        emotion = str(row.get("emotion", ""))
        text = row.get("text")
        if not emotion or not isinstance(text, str):
            continue
        if emotion in drop_labels:
            dropped[emotion] = dropped.get(emotion, 0) + 1
            continue
        if limit_per_emotion is not None and counts.get(emotion, 0) >= limit_per_emotion:
            continue
        texts.append(text)
        labels.append(emotion)
        ids.append(str(row.get("id") or f"{emotion}_{index:06d}"))
        counts[emotion] = counts.get(emotion, 0) + 1
    for label, n in dropped.items():
        logger.warning(
            "Dropped %d '%s' rows from the story file (pass --keep_neutral to keep them).",
            n, label,
        )
    return texts, labels, ids


def resolve_activation_suffix(raw_suffix: str | None, story_skip: int, neutral_skip: int) -> str | None:
    if raw_suffix is None:
        return None
    if raw_suffix.strip().lower() == "auto":
        return f"skip_story{story_skip}_neutral{neutral_skip}"
    return sanitize_artifact_suffix(raw_suffix)


# ---------- per-split extraction ----------

def resolve_split_stories_file(*, language: str, split: str) -> Path:
    """Locate the stories file for a given mode, with safe fallbacks.

    Stories are now model-agnostic: a single file per language is shared across
    every local model that extracts activations from it.

    'all' returns stories.jsonl (or legacy stories.json).
    'train'/'valid' return train_stories.jsonl / valid_stories.jsonl. If the
    requested split file is missing AND 'train' was requested, we fall back to
    stories.jsonl with a warning so an old layout still runs.
    """
    if split == "all":
        primary = stories_path(language)
    else:
        primary = story_split_path(language, split)
    if Path(primary).exists():
        return Path(primary)

    if split == "train":
        fallback = stories_path(language)
        if Path(fallback).exists():
            logger.warning(
                "Missing train split at %s; falling back to unsplit stories at %s.",
                primary, fallback,
            )
            return Path(fallback)

    legacy = legacy_stories_path(language)
    if Path(legacy).exists():
        return Path(legacy)
    raise FileNotFoundError(f"No stories file at {primary}; run script 01 first.")


def extract_and_save_split(
    *,
    split_tag: str | None,
    stories_file: Path,
    extractor: ActivationExtractor,
    model,
    tokenizer,
    n_layers: int,
    batch_size: int,
    skip: int,
    artifact_suffix: str | None,
    out_dir: Path,
    limit_per_emotion: int | None,
    base_metadata: dict,
    drop_labels: tuple[str, ...] = (),
) -> tuple[Path, int]:
    """Run extraction for one split (or unsplit 'all') and write artifacts.

    `split_tag` of None means legacy unsplit ('all') layout — no .<split>. tag.
    Returns (activations_path, n_rows).
    """
    story_rows = load_story_rows(stories_file)
    texts, labels, ids = flatten_stories(story_rows, limit_per_emotion, drop_labels)
    label_summary = ", ".join(
        f"{emotion}={labels.count(emotion)}" for emotion in sorted(set(labels))
    )
    logger.info(
        "[%s] Loaded %d rows from %s — emotions(%d): %s",
        split_tag or "all", len(texts), stories_file, len(set(labels)), label_summary,
    )

    activations = extractor.extract(
        texts=texts, model=model, tokenizer=tokenizer,
        n_layers=n_layers, batch_size=batch_size, skip_first_n_tokens=skip,
    )

    def _name(stem: str, ext: str) -> str:
        return activation_artifact_name(stem, split=split_tag, suffix=artifact_suffix, ext=ext)

    activations_path = out_dir / _name("activations", "npy")
    labels_path = out_dir / _name("labels", "json")
    texts_path = out_dir / _name("texts", "json")
    ids_path = out_dir / _name("ids", "json")
    metadata_path = out_dir / _name("metadata", "json")

    safe_save_array_to_nfs(activations_path, activations, logger_obj=logger)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False)
    with open(texts_path, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False)

    metadata = {
        **base_metadata,
        "split": split_tag,
        "stories_file": str(stories_file),
        "activations_path": str(activations_path),
        "labels_path": str(labels_path),
        "texts_path": str(texts_path),
        "ids_path": str(ids_path),
        "n_rows": int(activations.shape[0]),
        "n_layers": int(activations.shape[1]),
        "hidden_dim": int(activations.shape[2]),
        "n_emotions": int(len(set(labels))),
        "emotions": sorted(set(labels)),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("[%s] Saved activations: %s shape=%s", split_tag or "all", activations_path, activations.shape)
    logger.info("[%s] Saved labels/texts/ids/metadata in %s", split_tag or "all", out_dir)
    return activations_path, int(activations.shape[0])


# ---------- main ----------

def expand_splits(story_split: str, explicit_stories_file: str | None) -> List[str | None]:
    """Translate --story_split (and --stories_file override) into a list of split tags.

    The list elements are split tags ("train"/"valid") or None for legacy
    unsplit layout.
    """
    if explicit_stories_file:
        # Caller provided an explicit stories file: write legacy unsplit layout
        # (no split tag) — we don't know which split it is.
        return [None]
    if story_split == "both":
        return ["train", "valid"]
    if story_split == "all":
        return [None]
    return [story_split]


def main() -> None:
    setup_logging()
    set_seed(42)
    args = parse_args()

    scale_cfg = resolve_model_id(args.scale, args.variant, args.family)
    model_id = scale_cfg["hf_id"]
    cfg = load_models_config()
    ext_cfg = cfg["extraction"]
    language_cfg = resolve_language_cfg(args.language)

    # Resolve every split's stories file up front so we fail before loading the model.
    split_tags = expand_splits(args.story_split, args.stories_file)
    split_files: List[tuple[str | None, Path]] = []
    if args.stories_file:
        split_files.append((None, Path(args.stories_file)))
    else:
        for tag in split_tags:
            mode = "all" if tag is None else tag
            split_files.append((tag, resolve_split_stories_file(
                language=args.language, split=mode,
            )))

    # ---- model + extractor ----
    # models.yaml has always declared a per-scale `dtype`, but it used to be
    # ignored and every model loaded as bf16. Qwen3 runs on Turing cards, which
    # have no bf16 tensor cores (measured: 7.6 vs 97.7 TFLOPS fp16), so the key
    # now takes effect. Every pre-existing family declares bfloat16, i.e. the
    # old hardcoded value -- this is a no-op for them.
    loader = ModelLoader(
        model_id=model_id,
        dtype=resolve_model_dtype(args.model_dtype or str(scale_cfg.get("dtype", "bfloat16"))),
        trust_remote_code=bool(scale_cfg.get("trust_remote_code", False)),
    )
    model, tokenizer = loader.load()
    n_layers = int(scale_cfg["n_layers"])

    extractor = ActivationExtractor(max_seq_length=int(ext_cfg["max_seq_length"]))
    batch_size = int(args.batch_size) if args.batch_size is not None else int(ext_cfg["batch_size"])
    if args.scale == "large" and args.batch_size is None:
        batch_size = min(batch_size, 1)
    skip = (
        int(args.skip_first_n_tokens)
        if args.skip_first_n_tokens is not None
        else int(language_cfg["skip_first_n_tokens"])
    )
    neutral_skip = (
        int(args.neutral_skip_tokens)
        if args.neutral_skip_tokens is not None
        else int(language_cfg["neutral_skip_tokens"])
    )
    if skip < 0 or neutral_skip < 0:
        raise SystemExit("--skip_first_n_tokens and --neutral_skip_tokens must be >= 0.")
    artifact_suffix = resolve_activation_suffix(args.activation_suffix, skip, neutral_skip)

    out_dir = activations_dir(model_id, args.language)

    # ---- neutral (split-independent, single file) ----
    neutral_path = out_dir / activation_artifact_name(
        "neutral", split=None, suffix=artifact_suffix, ext="npy",
    )
    if args.skip_neutral:
        if not neutral_path.exists():
            raise SystemExit(
                f"--skip_neutral specified but {neutral_path} does not exist; "
                "run without --skip_neutral first."
            )
        logger.info("Skipping neutral extraction; reusing %s", neutral_path)
    else:
        neutral_texts = load_neutral_prompts(args.language)
        logger.info(
            "Extracting neutral activations: %d prompts, batch_size=%d, skip=%d",
            len(neutral_texts), batch_size, neutral_skip,
        )
        neutral_acts = extractor.extract(
            texts=neutral_texts, model=model, tokenizer=tokenizer,
            n_layers=n_layers, batch_size=batch_size, skip_first_n_tokens=neutral_skip,
        )
        safe_save_array_to_nfs(neutral_path, neutral_acts, logger_obj=logger)
        neutral_meta_name = (
            f"neutral.{artifact_suffix}.metadata.json" if artifact_suffix
            else "neutral.metadata.json"
        )
        neutral_meta_path = out_dir / neutral_meta_name
        with open(neutral_meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "model_id": model_id,
                "family": args.family,
                "scale": args.scale,
                "variant": args.variant,
                "language": args.language,
                "neutral_skip_tokens": int(neutral_skip),
                "n_neutral_prompts": int(len(neutral_texts)),
                "neutral_path": str(neutral_path),
                "n_layers": int(neutral_acts.shape[1]),
                "hidden_dim": int(neutral_acts.shape[2]),
            }, f, ensure_ascii=False, indent=2)
        logger.info("Saved neutrals: %s shape=%s", neutral_path, neutral_acts.shape)

    # ---- per-split story extraction ----
    base_metadata = {
        "model_id": model_id,
        "family": args.family,
        "scale": args.scale,
        "variant": args.variant,
        "language": args.language,
        "story_skip_first_n_tokens": int(skip),
        "neutral_skip_tokens": int(neutral_skip),
        "model_dtype": args.model_dtype or str(scale_cfg.get("dtype", "bfloat16")),
        "activation_suffix": artifact_suffix,
        "neutral_path": str(neutral_path),
    }
    for tag, stories_file in split_files:
        extract_and_save_split(
            split_tag=tag,
            stories_file=stories_file,
            extractor=extractor,
            model=model, tokenizer=tokenizer,
            n_layers=n_layers, batch_size=batch_size, skip=skip,
            artifact_suffix=artifact_suffix,
            out_dir=out_dir,
            limit_per_emotion=args.limit_per_emotion,
            base_metadata=base_metadata,
            drop_labels=() if args.keep_neutral else ("neutral",),
        )


if __name__ == "__main__":
    main()
