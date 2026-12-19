#!/usr/bin/env python
"""Import human-written emotion datasets as pipeline-compatible story trees.

Human-text validation (paper App. D.2): run the SAME readers + vector/probe
construction on human-authored emotional text, where no generator's lexicon or
stylistic distribution can be present.

Datasets (English), mapped onto core_20 labels:
  ed         EmpatheticDialogues *situations* (Rashkin et al. 2019) —
             first-person emotional situation descriptions; genre-matched to
             our synthetic stories but human-authored.
             8 exact label matches + 3 near-synonyms => 11 classes.
  goemotions GoEmotions (Demszky et al. 2020) — Reddit comments; deliberately
             different register (stronger stylistic OOD point).
             Single-label rows only => 10 classes.

Writes side trees compatible with 02_extract_activations (EMOTION_OUTPUTS_DIR):
  outputs_human_ed/en/stories/{stories,train_stories,valid_stories}.jsonl
  outputs_human_ge/en/stories/{...}

Rows carry: id, emotion (core_20 label), source_label (original dataset label),
topic (= source_label, for compatibility), text. Split is stratified 80/20,
seed 42. Per-class counts are equalized to min(class_count, --max_per_class).

Usage:
    python scripts/import_human_stories.py                # both datasets
    python scripts/import_human_stories.py --dataset ed
"""

import argparse
import csv
import io
import json
import random
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
from src.common import PROJECT_ROOT, load_emotions_config

RAW_DIR = PROJECT_ROOT / "data" / "human_raw"

ED_URL = "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
GE_BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"

# EmpatheticDialogues context label -> core_20 label.
# Tier 1: exact string matches with core_20; Tier 2: defensible near-synonyms.
ED_MAP = {
    "afraid": "afraid", "angry": "angry", "anxious": "anxious",
    "grateful": "grateful", "guilty": "guilty", "hopeful": "hopeful",
    "proud": "proud", "sad": "sad",
    "joyful": "happy", "content": "calm", "excited": "enthusiastic",
}

# GoEmotions label -> core_20 label (single-label rows only).
GE_MAP = {
    "joy": "happy", "fear": "afraid", "anger": "angry", "sadness": "sad",
    "pride": "proud", "gratitude": "grateful", "nervousness": "nervous",
    "optimism": "hopeful", "love": "loving", "remorse": "guilty",
}

TREES = {"ed": "outputs_human_ed", "goemotions": "outputs_human_ge"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="both", choices=["ed", "goemotions", "both"])
    p.add_argument("--min_words", type=int, default=8,
                   help="Drop texts shorter than this many whitespace words.")
    p.add_argument("--max_per_class", type=int, default=800)
    p.add_argument("--min_class_size", type=int, default=200,
                   help="Drop classes with fewer usable texts than this instead of "
                        "letting one rare class drag the equalized count down "
                        "(GoEmotions: proud=48, nervous=80 single-label rows).")
    p.add_argument("--valid_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {dest}")
        return dest
    print(f"  downloading {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def load_ed_rows() -> list[dict]:
    """One row per unique situation: {'source_label', 'text'}."""
    tar_path = download(ED_URL, RAW_DIR / "ed" / "empatheticdialogues.tar.gz")
    rows, seen_conv, seen_text = [], set(), set()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.name.endswith((".csv",)):
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            header = next(reader, None)
            if not header or "context" not in header:
                continue
            ci, pi, vi = header.index("context"), header.index("prompt"), header.index("conv_id")
            for parts in reader:
                if len(parts) <= max(ci, pi, vi):
                    continue
                conv = parts[vi]
                if conv in seen_conv:
                    continue
                seen_conv.add(conv)
                # ParlAI CSVs escape commas inside text as "_comma_"
                text = parts[pi].replace("_comma_", ",").strip()
                norm = " ".join(text.lower().split())
                if norm in seen_text:
                    continue
                seen_text.add(norm)
                rows.append({"source_label": parts[ci].strip(), "text": text})
    return rows


def load_ge_rows() -> list[dict]:
    """Single-label GoEmotions rows: {'source_label', 'text'}."""
    names_file = download(f"{GE_BASE}/emotions.txt", RAW_DIR / "goemotions" / "emotions.txt")
    id2name = [l.strip() for l in names_file.read_text().splitlines() if l.strip()]
    rows, seen_text = [], set()
    for split in ["train", "dev", "test"]:
        f = download(f"{GE_BASE}/{split}.tsv", RAW_DIR / "goemotions" / f"{split}.tsv")
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            text, label_ids = parts[0].strip(), parts[1].split(",")
            if len(label_ids) != 1:          # single-label rows only
                continue
            name = id2name[int(label_ids[0])]
            norm = " ".join(text.lower().split())
            if norm in seen_text:
                continue
            seen_text.add(norm)
            rows.append({"source_label": name, "text": text})
    return rows


def build_tree(dataset: str, rows: list[dict], mapping: dict, args: argparse.Namespace,
               core_emotions: set) -> None:
    rng = random.Random(args.seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        emotion = mapping.get(r["source_label"])
        if emotion is None:
            continue
        assert emotion in core_emotions, f"{emotion} not in core_20"
        if len(r["text"].split()) < args.min_words:
            continue
        by_class[emotion].append(r)

    print(f"[{dataset}] {len(by_class)} classes; per-class counts "
          f"{ {k: len(v) for k, v in sorted(by_class.items())} }")
    dropped = sorted(k for k, v in by_class.items() if len(v) < args.min_class_size)
    if dropped:
        print(f"[{dataset}] dropping {len(dropped)} class(es) under min_class_size="
              f"{args.min_class_size}: {dropped}")
        for k in dropped:
            del by_class[k]
    n_target = min(min(len(v) for v in by_class.values()), args.max_per_class)
    print(f"[{dataset}] equalizing remaining {len(by_class)} classes to n={n_target}")

    train_rows, valid_rows = [], []
    for emotion in sorted(by_class):
        pool = sorted(by_class[emotion], key=lambda r: r["text"])  # deterministic
        rng.shuffle(pool)
        picked = pool[:n_target]
        n_valid = max(1, int(round(n_target * args.valid_ratio)))
        for i, r in enumerate(picked):
            row = {
                "id": f"{emotion}_{dataset}_{i:05d}",
                "emotion": emotion,
                "source_label": r["source_label"],
                "topic": r["source_label"],
                "text": r["text"],
            }
            (valid_rows if i < n_valid else train_rows).append(row)

    out_dir = PROJECT_ROOT / TREES[dataset] / "en" / "stories"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in [("stories", train_rows + valid_rows),
                         ("train_stories", train_rows), ("valid_stories", valid_rows)]:
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[{dataset}] wrote {len(train_rows)} train / {len(valid_rows)} valid -> {out_dir}")
    counts = Counter(r["emotion"] for r in train_rows + valid_rows)
    print(f"[{dataset}] final per-emotion: { dict(sorted(counts.items())) }")


def main() -> None:
    args = parse_args()
    core = set(load_emotions_config()["core_20"])
    for name in ED_MAP.values():
        assert name in core, f"ED_MAP target {name} not in core_20"
    for name in GE_MAP.values():
        assert name in core, f"GE_MAP target {name} not in core_20"

    if args.dataset in ("ed", "both"):
        build_tree("ed", load_ed_rows(), ED_MAP, args, core)
    if args.dataset in ("goemotions", "both"):
        build_tree("goemotions", load_ge_rows(), GE_MAP, args, core)


if __name__ == "__main__":
    main()
