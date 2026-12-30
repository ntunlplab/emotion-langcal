#!/usr/bin/env python
"""Split row-based story JSONL into a topic-disjoint train/valid partition.

Topics are ordered by sha256("<seed>:<topic>") and the first round(80%) go to
train. The partition is computed once over all topics, so every emotion (and the
neutral condition) uses the same train and valid topics.

Inputs / outputs (defaults; the tree follows EMOTION_OUTPUTS_DIR):
    <tree>/<lang>/stories/stories.jsonl                    input (20 emotions, optionally + neutral)
    <tree>/<lang>/stories/train_stories.jsonl              the 20 emotions only
    <tree>/<lang>/stories/valid_stories.jsonl
  only when the input contains neutral narratives (emotion == "neutral"):
    <tree>/<lang>/stories/train_stories.with_neutral.jsonl the same split including neutral
    <tree>/<lang>/stories/valid_stories.with_neutral.jsonl (input of the --tp pass of run_extract.sh)
    <tree>/<lang>/stories/neutral_narratives.jsonl         all neutral narratives (input of
                                                           scripts/rq1_rerun/01_extract_neutral_narratives.py)
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import logging
from collections import Counter, defaultdict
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

NEUTRAL_LABEL = "neutral"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES))
    p.add_argument("--input_jsonl", default=None,
                   help="Optional explicit stories.jsonl path. Defaults to outputs/<lang>/stories/stories.jsonl.")
    p.add_argument("--output_train", default=None)
    p.add_argument("--output_valid", default=None)
    p.add_argument("--output_neutral", default=None,
                   help="Neutral-narrative file. Defaults to neutral_narratives.jsonl next to --output_train.")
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


def split_topics(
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

    topics_by_emotion: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        topics_by_emotion[str(row["emotion"])].add(str(row["topic"]))
    all_topics = sorted(set().union(*topics_by_emotion.values())) if topics_by_emotion else []
    for emotion, topics in sorted(topics_by_emotion.items()):
        if len(topics) != len(all_topics):
            logger.warning(
                "Emotion '%s' covers %d of %d topics; the design is unbalanced.",
                emotion, len(topics), len(all_topics),
            )
    # One partition for all labels: with per-label partitions, an emotion that
    # misses a topic would shift the cut and could put a topic in train for some
    # emotions and in valid for others.
    train_topics, valid_topics = split_topics(all_topics, train_ratio=train_ratio, seed=seed)

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    for row in rows:
        topic = str(row["topic"])
        out = dict(row)
        if topic in train_topics:
            out["split"] = "train"
            train_rows.append(out)
        else:
            out["split"] = "valid"
            valid_rows.append(out)

    stats: dict[str, dict[str, int]] = {}
    for emotion, topics in topics_by_emotion.items():
        stats[emotion] = {
            "train_topics": len(topics & train_topics),
            "valid_topics": len(topics & valid_topics),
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

    output_neutral = (Path(args.output_neutral) if args.output_neutral
                      else output_train.with_name("neutral_narratives.jsonl"))

    rows = read_jsonl(input_path)
    train_rows, valid_rows, stats = split_rows(
        rows,
        train_ratio=float(args.train_ratio),
        seed=int(args.seed),
    )
    is_neutral = lambda row: str(row["emotion"]) == NEUTRAL_LABEL  # noqa: E731
    neutral_rows = [row for row in rows if is_neutral(row)]
    # Emotion-only splits: the input of 02_extract_activations.py and the probes.
    write_jsonl(output_train, [row for row in train_rows if not is_neutral(row)])
    write_jsonl(output_valid, [row for row in valid_rows if not is_neutral(row)])
    extra_outputs: dict[str, str] = {}
    if neutral_rows:
        with_neutral = {
            "train": output_train.with_name(output_train.stem + ".with_neutral.jsonl"),
            "valid": output_valid.with_name(output_valid.stem + ".with_neutral.jsonl"),
        }
        write_jsonl(with_neutral["train"], train_rows)
        write_jsonl(with_neutral["valid"], valid_rows)
        write_jsonl(output_neutral, neutral_rows)
        per_topic = Counter(str(row["topic"]) for row in neutral_rows)
        if len(set(per_topic.values())) > 1:
            logger.warning("Neutral narratives per topic are not uniform: %s",
                           sorted(set(per_topic.values())))
        extra_outputs = {
            "output_train_with_neutral": str(with_neutral["train"]),
            "output_valid_with_neutral": str(with_neutral["valid"]),
            "output_neutral": str(output_neutral),
        }
        logger.info("Wrote %d neutral narratives over %d topics to %s, and the split "
                    "including them to %s / %s", len(neutral_rows), len(per_topic),
                    output_neutral, with_neutral["train"], with_neutral["valid"])
    else:
        logger.info("No neutral narratives in %s; %s is left as it is.", input_path, output_neutral)

    meta_path = output_train.with_name("story_split.meta.json")
    metadata = {
        "language": args.language,
        "input_jsonl": str(input_path),
        "output_train": str(output_train),
        "output_valid": str(output_valid),
        **extra_outputs,
        "train_ratio": float(args.train_ratio),
        "seed": int(args.seed),
        "total_rows": len(rows),
        "train_rows": sum(1 for row in train_rows if not is_neutral(row)),
        "valid_rows": sum(1 for row in valid_rows if not is_neutral(row)),
        "neutral_rows": len(neutral_rows),
        "per_emotion": stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Read %d story rows from %s", len(rows), input_path)
    logger.info("Wrote %d train rows to %s", metadata["train_rows"], output_train)
    logger.info("Wrote %d valid rows to %s", metadata["valid_rows"], output_valid)
    logger.info("Wrote split metadata to %s", meta_path)


if __name__ == "__main__":
    main()
