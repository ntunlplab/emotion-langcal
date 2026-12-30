#!/usr/bin/env python
"""Build the second-generator stimulus tree (outputs_gpt/) from GPT-OSS-120B stories.

Second-generator validation (paper App. D.1): the GPT-OSS stimuli are generated
with scripts/01_generate_stories.py into a separate source tree, with 10 stories
per topic and the neutral condition included, e.g.

    EMOTION_OUTPUTS_DIR=outputs_gptoss_raw NVAPI_KEY=... python scripts/01_generate_stories.py \\
        --language en --emotions core20_neutral --api_model openai/gpt-oss-120b --stories_per_topic 10

This script then subsamples that source tree to the design of the main stimuli
(20 emotions x 100 topics x 5 repeats, plus 5 neutral narratives per topic) and
writes, for each language,

    <dest>/<lang>/stories/stories.jsonl             the 20 emotions, repeats 0-4
    <dest>/<lang>/stories/neutral_narratives.jsonl  the neutral narratives, repeats 0-4

so that 01_split_stories -> run_extract.sh -> run_vectors.sh run unchanged under
EMOTION_OUTPUTS_DIR=outputs_gpt. Split it afterwards with

    EMOTION_OUTPUTS_DIR=outputs_gpt python scripts/01_split_stories.py --language en

The emotion topics must match the main tree (--reference_tree). In the released
GPT-OSS tree, zh and ko were generated from translations of the English topic list
rather than from data/topics_{zh,ko}.txt, so those two languages need
--allow_topic_mismatch and differ from outputs/ in topics as well as generator.

Usage:
    python scripts/import_gpt_stories.py --source_tree outputs_gptoss_raw
    python scripts/import_gpt_stories.py --source_tree outputs_gptoss_raw --languages en
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from src.common import PROJECT_ROOT, SUPPORTED_LANGUAGES, load_emotions_config

MAX_REPEAT = 4
NEUTRAL_LABEL = "neutral"


def _tree(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source_tree", required=True,
                   help="Tree written by 01_generate_stories.py for GPT-OSS-120B "
                        "(<tree>/<lang>/stories/stories.jsonl, 10 repeats, with neutral).")
    p.add_argument("--dest_tree", default="outputs_gpt",
                   help="Output tree (default: outputs_gpt).")
    p.add_argument("--reference_tree", default="outputs",
                   help="Main stimulus tree whose topics the GPT-OSS stories must cover (default: outputs).")
    p.add_argument("--languages", nargs="+", default=list(SUPPORTED_LANGUAGES))
    p.add_argument("--allow_topic_mismatch", action="store_true",
                   help="Downgrade the topic-set check to a warning (needed for zh and ko of the "
                        "released tree; see the module docstring). Such languages differ from the "
                        "main tree in topics as well as generator, so they are secondary evidence "
                        "only; en is the controlled generator-only comparison.")
    return p.parse_args()


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def import_language(lang: str, source_tree: Path, dest_tree: Path, reference_tree: Path,
                    core_emotions: set, allow_topic_mismatch: bool = False) -> None:
    src = source_tree / lang / "stories" / "stories.jsonl"
    reference = reference_tree / lang / "stories" / "stories.jsonl"
    if not src.exists():
        raise SystemExit(f"[{lang}] missing source stories: {src}")
    if not reference.exists():
        raise SystemExit(f"[{lang}] missing reference stories: {reference}")
    out_dir = dest_tree / lang / "stories"
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_topics = {row["topic"] for row in _read_jsonl(reference)}

    kept, neutral, dropped_repeat = [], [], 0
    for row in _read_jsonl(src):
        if row["repeat"] > MAX_REPEAT:
            dropped_repeat += 1
            continue
        (neutral if row["emotion"] == NEUTRAL_LABEL else kept).append(row)

    # Sanity: exact structural match with the main stimulus set.
    emo_counts = Counter(r["emotion"] for r in kept)
    topics = set(r["topic"] for r in kept)
    problems = []
    if set(emo_counts) != core_emotions:
        problems.append(f"emotion set mismatch: extra={set(emo_counts) - core_emotions}, "
                        f"missing={core_emotions - set(emo_counts)}")
    if set(emo_counts.values()) != {len(expected_topics) * (MAX_REPEAT + 1)}:
        problems.append(f"per-emotion counts not uniform at "
                        f"{len(expected_topics) * (MAX_REPEAT + 1)}: {sorted(set(emo_counts.values()))}")
    if topics != expected_topics:
        extra = sorted(topics - expected_topics)
        missing = sorted(expected_topics - topics)
        msg = (
            f"topic set mismatch vs {reference}: only "
            f"{len(topics & expected_topics)}/{len(expected_topics)} shared\n"
            f"    extra (in GPT set only, {len(extra)}): {extra[:5]}\n"
            f"    missing (in reference only, {len(missing)}): {missing[:5]}"
        )
        if allow_topic_mismatch:
            print(f"[{lang}] WARNING (--allow_topic_mismatch): {msg}\n"
                  f"[{lang}] WARNING: this tree differs from {reference_tree.name}/{lang} in "
                  f"generator AND topics; secondary robustness evidence only.")
        else:
            problems.append(msg)
    if neutral:
        per_topic = Counter(r["topic"] for r in neutral)
        if set(per_topic) != topics:
            problems.append(f"neutral narratives cover {len(set(per_topic) & topics)}/{len(topics)} "
                            "of the emotion topics")
        if set(per_topic.values()) != {MAX_REPEAT + 1}:
            problems.append(f"neutral narratives per topic not uniform at {MAX_REPEAT + 1}: "
                            f"{sorted(set(per_topic.values()))}")
    else:
        print(f"[{lang}] WARNING: no neutral narratives in {src}; generate them with "
              f"--emotions core20_neutral, or the topic-matched vectors cannot be built.")
    if problems:
        raise SystemExit(f"[{lang}] import sanity checks failed:\n  " + "\n  ".join(problems))

    _write_jsonl(out_dir / "stories.jsonl", kept)
    msg = f"[{lang}] wrote {len(kept)} stories -> {out_dir / 'stories.jsonl'}"
    if neutral:
        _write_jsonl(out_dir / "neutral_narratives.jsonl", neutral)
        msg += f", {len(neutral)} neutral narratives -> neutral_narratives.jsonl"
    print(f"{msg} (dropped {dropped_repeat} rows with repeat > {MAX_REPEAT})")


def main() -> None:
    args = parse_args()
    core_emotions = set(load_emotions_config()["core_20"])
    for lang in args.languages:
        import_language(lang, _tree(args.source_tree), _tree(args.dest_tree), _tree(args.reference_tree),
                        core_emotions, allow_topic_mismatch=args.allow_topic_mismatch)


if __name__ == "__main__":
    main()
