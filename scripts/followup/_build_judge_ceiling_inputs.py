#!/usr/bin/env python3
"""Judge ceiling for the 20-emotion specificity experiment: labelled stimulus stories.

If steering toward `anxious` and toward `nervous` yields continuations the judge cannot
tell apart, that is evidence about the directions only if the judge can tell the two
emotions apart at all. This script lays out held-out stimulus stories, whose emotion is
known, as a pseudo steering run, so the ordinary judge path (scripts/pack_judge_bundle.py
--run_glob, scripts/import_judge_bundle.py) labels them with the same 20-way question as
the steered continuations. The judged confusion matrix is the ceiling the steering
confusion is read against.

For each language: the first --n_per_emotion valid-split stories of every core emotion,
in file order. Rows use condition `gold`, `emotion` = the story's label, alpha 0.
`names_emotion` records whether the story contains its own emotion word (as listed in
config/languages.yaml), since such stories make the ceiling optimistic; the judge never
sees that field.

    python scripts/followup/_build_judge_ceiling_inputs.py --languages en,zh,fr,ar

Writes analysis/<model_tag>/steering_generation_spec_goldstories_<lang>/
{generations.scored.jsonl, judge_emotions.json}. The stories are model-agnostic; the
model tag only decides where the pseudo run lives. CPU only.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from collections import defaultdict

from src.analysis_utils import analysis_dir
from src.common import (resolve_language_cfg, resolve_emotions, resolve_model_id, short_model_tag,
                        story_split_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", default="ministral")
    ap.add_argument("--scale", default="large")
    ap.add_argument("--variant", default="instruct")
    ap.add_argument("--languages", default="en,zh,fr,ar")
    ap.add_argument("--n_per_emotion", type=int, default=50)
    args = ap.parse_args()
    emotions = resolve_emotions("core20")
    tag = short_model_tag(resolve_model_id(args.scale, args.variant, args.family)["hf_id"])
    for lang in [l.strip() for l in args.languages.split(",") if l.strip()]:
        words = resolve_language_cfg(lang).get("emotion_words", {})
        by_emotion = defaultdict(list)
        with open(story_split_path(lang, "valid"), encoding="utf-8") as f:
            for line in f.read().split("\n"):
                if line.strip():
                    s = json.loads(line)
                    by_emotion[s["emotion"]].append(s)
        rows = []
        for e in emotions:
            picked = by_emotion[e][:args.n_per_emotion]
            if len(picked) < args.n_per_emotion:
                raise SystemExit(f"[{lang}] only {len(picked)} valid stories for {e}")
            word = str(words.get(e, e)).lower()
            for i, s in enumerate(picked):
                rows.append({"target": lang, "source": lang, "prompt_idx": i, "seed_id": s["id"],
                             "emotion": e, "condition": "gold", "alpha": 0.0, "dir_idx": 0,
                             "text": s["text"], "names_emotion": word in s["text"].lower()})
        out = analysis_dir(tag) / f"steering_generation_spec_goldstories_{lang}"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "generations.scored.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / "judge_emotions.json").write_text(json.dumps(emotions))
        leak = sum(r["names_emotion"] for r in rows) / len(rows)
        print(f"[{lang}] {len(rows)} stories -> {out}  (name their own emotion word: {leak:.0%})")


if __name__ == "__main__":
    main()
