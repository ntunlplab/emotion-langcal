#!/usr/bin/env python3
"""Macro AUROC of the four decision models on the full stimulus corpora.

Merges the 50-per-cell sample (glide_runs/stories_full, stories_gpt) with the full-corpus
shards (glide_runs/all_shards/{sa,sg}_<lang>, rows the sample did not cover), then reports
  * per annotator, macro AUROC over the 20 emotions pooled over all 14 languages
  * per language group (high-resource, sw, ps, yo), the range over the annotators of each
    annotator's mean per-language macro AUROC, and the range over annotators and the
    group's languages (the two agree for a single language)
  * coverage, so a partly finished annotator is visible
Same metric as compare_annotators.py (emotional stories only, one-vs-rest on P(emotion)).

    python scripts/decision_models/full_corpus_auroc.py [--runs glide_runs] [--out ...]

The full-corpus shards are prepare-stories request files built with --per_cell 0, one
folder per generator and language, each holding the results_<annotator>.jsonl files:
glide_runs/all_shards/sa_<lang>/ (outputs/) and sg_<lang>/ (outputs_gpt/, built with
--outputs_dir outputs_gpt --generator gptoss --allow_missing so that ids match the sample).
"""
import argparse
import glob
import os
import sys
from collections import defaultdict
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_annotators as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
TREES = {"Gemma-4": ("stories_full", "sa", 147000), "GPT-OSS": ("stories_gpt", "sg", 140000)}
HIGH = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl"]


def load_tree(runs, sample, prefix):
    rows = defaultdict(dict)                      # annotator -> id -> row
    dirs = [os.path.join(runs, sample)] + sorted(glob.glob(os.path.join(runs, "all_shards", prefix + "_*")))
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


def fmt_range(vals):
    vals = [v for v in vals if v == v]            # drop NaN
    return f"{min(vals):.2f}–{max(vals):.2f}" if vals else "—"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "glide_runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis", "robustness", "full_corpus_auroc.md"))
    args = ap.parse_args()
    out = ["# Decision-model macro AUROC on the full corpora", ""]
    for tree, (sample, prefix, total) in TREES.items():
        data = load_tree(args.runs, sample, prefix)
        A = C.ordered(data)
        if not A:
            out += [f"## {tree} stimuli", "", "No result files found.", ""]
            continue
        out += [f"## {tree} stimuli", "", "| annotator | rows | coverage | pooled macro AUROC |", "|---|---|---|---|"]
        per = {}
        for a in A:
            per[a] = C.story_metrics(data[a])
            out.append(f"| {a} | {len(data[a])} | {len(data[a]) / total:.1%} | {pooled_auroc(data[a]):.3f} |")
        out += ["", "| group | range over annotators (group mean of per-language macro AUROC) "
                "| range over annotators and languages |", "|---|---|---|"]
        groups = {"high-resource": HIGH, "sw": ["sw"], "ps": ["ps"], "yo": ["yo"]}
        for g, langs in groups.items():
            means = [C.mean([per[a][l]["auroc"] for l in langs if l in per[a]]) for a in A]
            cells = [per[a][l]["auroc"] for a in A for l in langs if l in per[a]]
            out.append(f"| {g} | {fmt_range(means)} | {fmt_range(cells)} |")
        out.append("")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("->", args.out)


if __name__ == "__main__":
    main()
