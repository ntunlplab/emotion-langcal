#!/usr/bin/env python3
"""Macro AUROC of the four decision models on the full stimulus corpora.

Merges the 50-per-cell sample (glide_runs/stories_full, stories_gpt) with the full-corpus
shards (glide_runs/all_shards/{sa,sg}_<lang>, rows the sample did not cover), then reports
  * per annotator, macro AUROC over the 20 emotions pooled over all 14 languages
  * per language group (high-resource, sw, ps, yo), the range over the four annotators
  * coverage, so a partly finished annotator is visible
Same metric as compare_annotators.py (emotional stories only, one-vs-rest on P(emotion)).

    python scripts/decision_models/full_corpus_auroc.py
"""
import glob
import os
import sys
from collections import defaultdict
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_annotators as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(ROOT, "glide_runs")
TREES = {"Gemma-4": ("stories_full", "sa", 147000), "GPT-OSS": ("stories_gpt", "sg", 140000)}
HIGH = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl"]


def load_tree(sample, prefix):
    rows = defaultdict(dict)                      # annotator -> id -> row
    dirs = [os.path.join(RUNS, sample)] + sorted(glob.glob(os.path.join(RUNS, "all_shards", prefix + "_*")))
    for d in dirs:
        for a, rs in C.collect(d).items():
            for r in rs:
                rows[a][r["id"]] = r
    return {a: list(v.values()) for a, v in rows.items()}


def pooled_auroc(rows):
    probs = defaultdict(list)
    for r in rows:
        if r["gold"] != "neutral":
            probs[r["gold"]].append(r["answers"]["emotion"]["probabilities"])
    return mean(C.auroc([p[e] for p in probs[e]], [p[e] for g, ps in probs.items() if g != e for p in ps])
                for e in C.EMOTIONS20)


def main():
    out = ["# Decision-model macro AUROC on the full corpora", ""]
    for tree, (sample, prefix, total) in TREES.items():
        data = load_tree(sample, prefix)
        A = C.ordered(data)
        out += [f"## {tree} stimuli", "", "| annotator | rows | coverage | pooled macro AUROC |", "|---|---|---|---|"]
        per = {}
        for a in A:
            per[a] = C.story_metrics(data[a])
            out.append(f"| {a} | {len(data[a])} | {len(data[a]) / total:.1%} | {pooled_auroc(data[a]):.3f} |")
        out += ["", "| group | range over annotators |", "|---|---|"]
        groups = {"high-resource": HIGH, "sw": ["sw"], "ps": ["ps"], "yo": ["yo"]}
        for g, langs in groups.items():
            vals = [per[a][l]["auroc"] for a in A for l in langs if l in per[a]]
            out.append(f"| {g} | {min(vals):.2f}–{max(vals):.2f} |")
        out.append("")
    path = os.path.join(ROOT, "analysis/robustness/full_corpus_auroc.md")
    open(path, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("->", path)


if __name__ == "__main__":
    main()
