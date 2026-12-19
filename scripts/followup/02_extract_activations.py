#!/usr/bin/env python
# CODE REVIEW: PASSED - 2026-06-19
# Verified: Categories 1 (HF hooks via ActivationExtractor), 2 (multi-GPU), 6 (file I/O)
"""Extract per-layer residual-stream activations for emotion + neutral stories.

Follow-up pipeline differences from the legacy extractor:
  * The neutral baseline is the generated *neutral stories* — rows whose
    ``emotion == "neutral"`` inside stories.jsonl, topic-aligned to every
    emotion. They are extracted as ordinary labeled rows, so there is NO
    separate ``neutral.npy`` and no ``data/neutral_prompts.txt`` read here.
  * ``--skip_first_n_tokens`` defaults to 0 (no token skipping; direct
    mean-pool). Set 25/50/100 for skip-token ablations (pair with
    ``--activation_suffix auto`` to tag the files ``...skip50...``).
  * A per-row ``topics.<split>.json`` artifact is written so script 03 can form
    topic-paired vectors.
  * ``--store_layers`` defaults to ``target`` (only the round(n_layers*2/3) layer
    is captured+stored, so activations.<split>.npy is (n, 1, hidden) — ~n_layers
    smaller). Use ``--store_layers all`` for a layer-separation study. The stored
    layer index/indices are recorded in metadata as ``layer_indices``.

Default behavior (`--story_split both`): extracts BOTH train and valid splits
in one model load and writes, per split:

    outputs/<lang>/activations/<model_tag>/
        activations.<split>.npy
        labels.<split>.json     texts.<split>.json
        ids.<split>.json        topics.<split>.json
        metadata.<split>.json

Backward-compatible modes:
  --story_split train | valid : write only that split.
  --story_split all           : read full stories.jsonl, write legacy unsplit
                                activations.npy / labels.json / ... (no split tag).

Usage:
    python scripts/followup/02_extract_activations.py --family llama --scale medium --variant instruct --language en
    python scripts/followup/02_extract_activations.py --family llama --scale medium --variant instruct --story_split train
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import logging
from pathlib import Path
from typing import List, Tuple

from src.activation_extractor import ActivationExtractor
from src.common import (
    SUPPORTED_LANGUAGES,
    activation_artifact_name,
    activations_dir,
    get_model_families,
    legacy_stories_path,
    load_models_config,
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
    p.add_argument("--family", default="llama", choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--limit_per_emotion", type=int, default=None,
                   help="Optional: cap stories per emotion/neutral (for quick sanity runs)")
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES),
                   help="Language for stories/output paths (default: en)")
    p.add_argument("--story_split", default="both", choices=STORY_SPLIT_CHOICES,
                   help=("Which story split(s) to extract. 'both' (default) writes "
                         "activations.train.npy and activations.valid.npy in one run. "
                         "'train' / 'valid' do just that split. 'all' reads stories.jsonl "
                         "and writes the legacy unsplit activations.npy."))
    p.add_argument("--stories_file", default=None,
                   help="Optional explicit story JSONL/JSON path. Overrides --story_split.")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override extraction.batch_size (e.g. lower it to fit a smaller GPU)")
    p.add_argument("--skip_first_n_tokens", type=int, default=0,
                   help=("Tokens to skip before mean-pooling (default 0 = no skip, the "
                         "main protocol). Set 25/50/100 for skip-token ablations."))
    p.add_argument("--store_layers", default="target", choices=["target", "all"],
                   help=("Which decoder layers to capture+store. 'target' (default, main "
                         "protocol) keeps only the round(n_layers*fraction) layer => "
                         "activations.<split>.npy is (n, 1, hidden). 'all' keeps every "
                         "layer (n, n_layers, hidden) for a layer-separation study."))
    p.add_argument("--target_layer_fraction", type=float, default=2.0 / 3.0,
                   help="Target layer = round(n_layers * fraction) when --store_layers target (default 2/3).")
    p.add_argument(
        "--activation_suffix",
        default=None,
        help=(
            "Optional filename suffix for ablations. Use 'auto' to write files like "
            "activations.train.skip50.npy."
        ),
    )
    p.add_argument("--model_dtype", default=None, choices=["bfloat16", "float16"],
                   help="Override models.yaml's dtype for this run (e.g. float16 on Turing "
                        "cards for a family declared bfloat16).")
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
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return (texts, labels, ids, topics) aligned to the surviving rows."""
    texts: List[str] = []
    labels: List[str] = []
    ids: List[str] = []
    topics: List[str] = []
    counts: dict[str, int] = {}
    for index, row in enumerate(story_rows):
        emotion = str(row.get("emotion", ""))
        text = row.get("text")
        if not emotion or not isinstance(text, str):
            continue
        if limit_per_emotion is not None and counts.get(emotion, 0) >= limit_per_emotion:
            continue
        texts.append(text)
        labels.append(emotion)
        ids.append(str(row.get("id") or f"{emotion}_{index:06d}"))
        topics.append(str(row.get("topic", "")))
        counts[emotion] = counts.get(emotion, 0) + 1
    return texts, labels, ids, topics


def resolve_activation_suffix(raw_suffix: str | None, story_skip: int) -> str | None:
    if raw_suffix is None:
        return None
    if raw_suffix.strip().lower() == "auto":
        return f"skip{story_skip}"
    return sanitize_artifact_suffix(raw_suffix)


# ---------- per-split extraction ----------

def resolve_split_stories_file(*, language: str, split: str) -> Path:
    """Locate the stories file for a given mode, with safe fallbacks.

    Stories are model-agnostic: a single file per language is shared across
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
    layer_indices: List[int],
    batch_size: int,
    skip: int,
    artifact_suffix: str | None,
    out_dir: Path,
    limit_per_emotion: int | None,
    base_metadata: dict,
) -> tuple[Path, int]:
    """Run extraction for one split (or unsplit 'all') and write artifacts.

    `split_tag` of None means legacy unsplit ('all') layout — no .<split>. tag.
    Returns (activations_path, n_rows).
    """
    story_rows = load_story_rows(stories_file)
    texts, labels, ids, topics = flatten_stories(story_rows, limit_per_emotion)
    label_summary = ", ".join(
        f"{emotion}={labels.count(emotion)}" for emotion in sorted(set(labels))
    )
    logger.info(
        "[%s] Loaded %d rows from %s — labels(%d): %s",
        split_tag or "all", len(texts), stories_file, len(set(labels)), label_summary,
    )

    activations = extractor.extract(
        texts=texts, model=model, tokenizer=tokenizer,
        n_layers=n_layers, batch_size=batch_size, skip_first_n_tokens=skip,
        layer_indices=layer_indices,
    )

    def _name(stem: str, ext: str) -> str:
        return activation_artifact_name(stem, split=split_tag, suffix=artifact_suffix, ext=ext)

    activations_path = out_dir / _name("activations", "npy")
    labels_path = out_dir / _name("labels", "json")
    texts_path = out_dir / _name("texts", "json")
    ids_path = out_dir / _name("ids", "json")
    topics_path = out_dir / _name("topics", "json")
    metadata_path = out_dir / _name("metadata", "json")

    safe_save_array_to_nfs(activations_path, activations, logger_obj=logger)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False)
    with open(texts_path, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False)
    with open(topics_path, "w", encoding="utf-8") as f:
        json.dump(topics, f, ensure_ascii=False)

    metadata = {
        **base_metadata,
        "split": split_tag,
        "stories_file": str(stories_file),
        "activations_path": str(activations_path),
        "labels_path": str(labels_path),
        "texts_path": str(texts_path),
        "ids_path": str(ids_path),
        "topics_path": str(topics_path),
        "n_rows": int(activations.shape[0]),
        "n_layers_stored": int(activations.shape[1]),
        "layer_indices": [int(i) for i in layer_indices],
        "hidden_dim": int(activations.shape[2]),
        "n_labels": int(len(set(labels))),
        "labels": sorted(set(labels)),
        "n_topics": int(len(set(t for t in topics if t))),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("[%s] Saved activations: %s shape=%s", split_tag or "all", activations_path, activations.shape)
    logger.info("[%s] Saved labels/texts/ids/topics/metadata in %s", split_tag or "all", out_dir)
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

    skip = int(args.skip_first_n_tokens)
    if skip < 0:
        raise SystemExit("--skip_first_n_tokens must be >= 0.")
    artifact_suffix = resolve_activation_suffix(args.activation_suffix, skip)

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

    frac = float(args.target_layer_fraction)
    target_layer = max(0, min(int(round(n_layers * frac)), n_layers - 1))
    layer_indices = list(range(n_layers)) if args.store_layers == "all" else [target_layer]
    logger.info(
        "store_layers=%s -> capturing %d/%d layer(s): %s (target_layer=%d, fraction=%.4f)",
        args.store_layers, len(layer_indices), n_layers, layer_indices, target_layer, frac,
    )

    extractor = ActivationExtractor(max_seq_length=int(ext_cfg["max_seq_length"]))
    batch_size = int(args.batch_size) if args.batch_size is not None else int(ext_cfg["batch_size"])
    if args.scale == "large" and args.batch_size is None:
        batch_size = min(batch_size, 1)

    out_dir = activations_dir(model_id, args.language)

    # ---- per-split story extraction (neutral is just label=="neutral" rows) ----
    base_metadata = {
        "model_id": model_id,
        "family": args.family,
        "scale": args.scale,
        "variant": args.variant,
        "language": args.language,
        "story_skip_first_n_tokens": int(skip),
        "activation_suffix": artifact_suffix,
        "neutral_source": "neutral_label_stories",
        "store_layers": args.store_layers,
        "n_layers_full": int(n_layers),
        "target_layer_fraction": float(frac),
        "target_layer": int(target_layer),
        "model_dtype": args.model_dtype or str(scale_cfg.get("dtype", "bfloat16")),
    }
    for tag, stories_file in split_files:
        extract_and_save_split(
            split_tag=tag,
            stories_file=stories_file,
            extractor=extractor,
            model=model, tokenizer=tokenizer,
            n_layers=n_layers, layer_indices=layer_indices, batch_size=batch_size, skip=skip,
            artifact_suffix=artifact_suffix,
            out_dir=out_dir,
            limit_per_emotion=args.limit_per_emotion,
            base_metadata=base_metadata,
        )


if __name__ == "__main__":
    main()
