#!/usr/bin/env python
"""Split row-based story JSONL into train/valid by topic within each emotion.

Stories are now model-agnostic (one shared file per language), so this script
no longer takes --family/--scale/--variant — only --language.

Inputs / outputs (defaults):
    outputs/<lang>/stories/stories.jsonl
    outputs/<lang>/stories/train_stories.jsonl
    outputs/<lang>/stories/valid_stories.jsonl
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.common import (
    SUPPORTED_LANGUAGES,
    set_seed,
    setup_logging,
    stories_path,
    story_split_path,
)

logger = logging.getLogger("scripts.01_split_stories")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES))
    p.add_argument("--input_jsonl", default=None,
                   help="Optional explicit stories.jsonl path. Defaults to outputs/<lang>/stories/stories.jsonl.")
    p.add_argument("--output_train", default=None)
    p.add_argument("--output_valid", default=None)
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def stable_topic_key(topic: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{topic}".encode("utf-8")).hexdigest()
    return digest


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"Row {line_no} in {path} is not an object.")
            if not row.get("emotion") or not row.get("topic") or not isinstance(row.get("text"), str):
                raise ValueError(
                    f"Row {line_no} in {path} must include emotion, topic, and text fields."
                )
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_topics_for_emotion(
    topics: list[str],
    *,
    train_ratio: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    ordered = sorted(set(topics), key=lambda topic: stable_topic_key(topic, seed))
    if not ordered:
        return set(), set()
    n_train = int(round(len(ordered) * train_ratio))
    if len(ordered) > 1:
        n_train = max(1, min(n_train, len(ordered) - 1))
    else:
        n_train = 1
    train_topics = set(ordered[:n_train])
    valid_topics = set(ordered[n_train:])
    return train_topics, valid_topics


def split_rows(
    rows: list[dict[str, Any]],
    *,
    train_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, int]]]:
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("--train_ratio must be between 0 and 1.")

    topics_by_emotion: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        topics_by_emotion[str(row["emotion"])].append(str(row["topic"]))

    split_by_emotion = {
        emotion: split_topics_for_emotion(topics, train_ratio=train_ratio, seed=seed)
        for emotion, topics in topics_by_emotion.items()
    }

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    for row in rows:
        emotion = str(row["emotion"])
        topic = str(row["topic"])
        train_topics, _valid_topics = split_by_emotion[emotion]
        out = dict(row)
        if topic in train_topics:
            out["split"] = "train"
            train_rows.append(out)
        else:
            out["split"] = "valid"
            valid_rows.append(out)

    stats: dict[str, dict[str, int]] = {}
    for emotion, (train_topics, valid_topics) in split_by_emotion.items():
        stats[emotion] = {
            "train_topics": len(train_topics),
            "valid_topics": len(valid_topics),
            "train_rows": sum(1 for row in train_rows if str(row.get("emotion")) == emotion),
            "valid_rows": sum(1 for row in valid_rows if str(row.get("emotion")) == emotion),
        }
    return train_rows, valid_rows, stats


def main() -> None:
    setup_logging()
    args = parse_args()
    set_seed(int(args.seed))

    input_path = Path(args.input_jsonl) if args.input_jsonl else stories_path(args.language)
    output_train = Path(args.output_train) if args.output_train else story_split_path(args.language, "train")
    output_valid = Path(args.output_valid) if args.output_valid else story_split_path(args.language, "valid")

    rows = read_jsonl(input_path)
    train_rows, valid_rows, stats = split_rows(
        rows,
        train_ratio=float(args.train_ratio),
        seed=int(args.seed),
    )
    write_jsonl(output_train, train_rows)
    write_jsonl(output_valid, valid_rows)

    meta_path = output_train.with_name("story_split.meta.json")
    metadata = {
        "language": args.language,
        "input_jsonl": str(input_path),
        "output_train": str(output_train),
        "output_valid": str(output_valid),
        "train_ratio": float(args.train_ratio),
        "seed": int(args.seed),
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "per_emotion": stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Read %d story rows from %s", len(rows), input_path)
    logger.info("Wrote %d train rows to %s", len(train_rows), output_train)
    logger.info("Wrote %d valid rows to %s", len(valid_rows), output_valid)
    logger.info("Wrote split metadata to %s", meta_path)


if __name__ == "__main__":
    main()
