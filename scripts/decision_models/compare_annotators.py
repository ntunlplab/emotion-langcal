#!/usr/bin/env python3
"""Compare decision-model annotators on the stimuli and on the steering judge.

Reads the per-annotator result files written by glide_validate.py `run`:

    glide_runs/stories_full/results_<annotator>.jsonl   Gemma-4-31B stimuli
    glide_runs/stories_gpt/results_<annotator>.jsonl    GPT-OSS-120B stimuli (no neutral)
    glide_runs/steering_full/results_<annotator>.jsonl  steering continuations

and writes glide_runs/compare/report.md with:

  1. Stimuli: per language x annotator macro AUROC, near-synonym-group top-1, valence
     accuracy, neutral recall; agreement between annotators.
  2. Same-family check: the Gemma-based annotator (karpo) against the others on
     Gemma-written vs GPT-OSS-written stimuli. If karpo favoured its own family's
     prose, its advantage would be larger on the Gemma stimuli.
  3. Steering: agreement of each annotator with the GPT-OSS-120B judge, and
     LangCal - Raw cross-language hit rate per model under every annotator, over
     each model's language-gated targets (paper rule, baseline language_ok >= 0.5).

    python scripts/decision_models/compare_annotators.py
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glide_validate import (EMOTIONS20, GROUP_OF, LANG_NAME, STEER_OPTIONS, auroc,  # noqa: E402
                            cohen_kappa, fmt, mean, valence)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANNOT_ORDER = ["glide", "metaencoder", "standardone", "karpo"]
ANNOT_LABEL = {"glide": "GLiDE (Qwen)", "metaencoder": "MetaEncoder (Meta)",
               "standardone": "StandardOne (Mistral)", "karpo": "karpo (Gemma)"}
LANGS = list(LANG_NAME)
# Paper steering gate: targets whose no-intervention language validity is below 0.5.
GATED_OUT = {"Ministral-3-14B-Instruct-2512-BF16": {"yo"}, "gemma-4-E4B-it": {"yo"},
             "Qwen3-8B": {"ps", "yo"}, "Qwen2.5-7B-Instruct": {"ko", "sw", "ps", "yo"}}
MODEL_LABEL = {"Ministral-3-14B-Instruct-2512-BF16": "Ministral-3 14B", "Qwen3-8B": "Qwen-3 8B",
               "Qwen2.5-7B-Instruct": "Qwen-2.5 7B", "gemma-4-E4B-it": "Gemma-4 E4B"}


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f.read().split("\n"):
            if line.strip():
                r = json.loads(line)
                if r["id"] not in rows or "error" not in r:
                    rows[r["id"]] = r
    return [r for r in rows.values() if r.get("answers")]


def annotator_of(path):
    return os.path.basename(path)[len("results_"):-len(".jsonl")]


def top(p):
    return max(p, key=p.get)


def collect(run_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "results_*.jsonl"))):
        out[annotator_of(p)] = load(p)
    return out


def ordered(annots):
    return [a for a in ANNOT_ORDER if a in annots] + sorted(a for a in annots if a not in ANNOT_ORDER)


# ---------------------------------------------------------------------------

def story_metrics(rows):
    """Per-language metrics; AUROC over the 20 emotions uses emotional stories only,
    so trees with and without neutral narratives are comparable."""
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["lang"]].append(r)
    res = {}
    for lang, rs in by_lang.items():
        emo = [r for r in rs if r["gold"] != "neutral"]
        neu = [r for r in rs if r["gold"] == "neutral"]
        probs = defaultdict(list)
        for r in emo:
            probs[r["gold"]].append(r["answers"]["emotion"]["probabilities"])
        aucs = []
        for e in EMOTIONS20:
            pos = [p[e] for p in probs.get(e, [])]
            neg = [p[e] for g, ps in probs.items() if g != e for p in ps]
            aucs.append(auroc(pos, neg))
        preds = [top(r["answers"]["emotion"]["probabilities"]) for r in emo]
        res[lang] = {
            "n": len(rs),
            "auroc": mean(aucs),
            "top1": mean([float(p == r["gold"]) for p, r in zip(preds, emo)]),
            "group": mean([float(p == r["gold"] or (GROUP_OF.get(p) is not None and GROUP_OF.get(p) == GROUP_OF.get(r["gold"])))
                           for p, r in zip(preds, emo)]),
            "valence": mean([float(valence(p) == valence(r["gold"])) for p, r in zip(preds, emo)]),
            "neutral": mean([float(top(r["answers"]["emotion"]["probabilities"]) == "neutral") for r in neu]) if neu else float("nan"),
        }
    return res


def fleiss_kappa(label_lists):
    """label_lists: list of per-item lists of labels (one per rater)."""
    items = [l for l in label_lists if len(l) >= 2]
    if not items:
        return float("nan")
    n = len(items[0])
    cats = sorted({c for l in items for c in l})
    pj = Counter()
    P = []
    for l in items:
        c = Counter(l)
        P.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
        pj.update(c)
    total = len(items) * n
    pe = sum((pj[c] / total) ** 2 for c in cats)
    pbar = sum(P) / len(P)
    return (pbar - pe) / (1 - pe) if pe < 1 else float("nan")


def stories_section(md, label, data):
    annots = ordered(data)
    mets = {a: story_metrics(data[a]) for a in annots}
    langs = [l for l in LANGS if any(l in mets[a] for a in annots)]
    for key, title in (("auroc", "macro AUROC over 20 emotions"), ("group", "near-synonym-group top-1"),
                       ("valence", "valence accuracy"), ("neutral", "neutral recall")):
        if key == "neutral" and all(math.isnan(mets[a][l]["neutral"]) for a in annots for l in langs if l in mets[a]):
            continue
        md += [f"### {label}: {title}", "",
               "| lang | " + " | ".join(ANNOT_LABEL.get(a, a) for a in annots) + " |",
               "|---|" + "---|" * len(annots)]
        for l in langs:
            md.append(f"| {l} | " + " | ".join(fmt(mets[a].get(l, {}).get(key), 3) for a in annots) + " |")
        md.append("| **mean** | " + " | ".join(fmt(mean([mets[a][l][key] for l in langs if l in mets[a]]), 3)
                                             for a in annots) + " |")
        md.append("")
    # agreement between annotators on the same stories
    if len(annots) >= 2:
        byid = defaultdict(dict)
        for a in annots:
            for r in data[a]:
                byid[r["id"]][a] = top(r["answers"]["emotion"]["probabilities"])
        common = [v for v in byid.values() if len(v) == len(annots)]
        md += [f"### {label}: agreement between annotators (top-1 label, {len(common)} stories rated by all)", "",
               "| | " + " | ".join(ANNOT_LABEL.get(a, a) for a in annots) + " |", "|---|" + "---|" * len(annots)]
        for a in annots:
            cells = []
            for b in annots:
                cells.append("—" if a == b else fmt(cohen_kappa([v[a] for v in common], [v[b] for v in common]), 2))
            md.append(f"| {ANNOT_LABEL.get(a, a)} | " + " | ".join(cells) + " |")
        md += ["", f"Fleiss κ over all annotators: {fmt(fleiss_kappa([[v[a] for a in annots] for v in common]), 3)} "
                   "(cells above are pairwise Cohen κ).", ""]
    return mets


def same_family_section(md, gem, gpt):
    annots = [a for a in ordered(gem) if a in gpt]
    if "karpo" not in annots or len(annots) < 2:
        md += ["## Same-family check", "", "Needs karpo plus at least one other annotator on both stimulus sets.", ""]
        return
    langs = [l for l in LANGS if all(l in gem[a] and l in gpt[a] for a in annots)]
    md += ["## Same-family check: karpo (Gemma-based) on Gemma- vs GPT-OSS-written stimuli", "",
           "Advantage = karpo's macro AUROC minus the mean of the other annotators, per language. "
           "A same-family preference would make the advantage larger on the Gemma stimuli. "
           "Topics differ between the two stimulus sets, so compare the advantage, not raw AUROC.", "",
           "| lang | adv. on Gemma stimuli | adv. on GPT-OSS stimuli | difference |", "|---|---|---|---|"]
    diffs = []
    for l in langs:
        ag = gem["karpo"][l]["auroc"] - mean([gem[a][l]["auroc"] for a in annots if a != "karpo"])
        ap = gpt["karpo"][l]["auroc"] - mean([gpt[a][l]["auroc"] for a in annots if a != "karpo"])
        diffs.append(ag - ap)
        md.append(f"| {l} | {ag:+.3f} | {ap:+.3f} | {ag - ap:+.3f} |")
    rng = random.Random(0)
    bs = sorted(mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(5000))
    md += [f"| **mean** | | | **{mean(diffs):+.3f}** [{bs[124]:+.3f}, {bs[4874]:+.3f}] |", "",
           "Interval: 95% bootstrap over languages.", ""]


# ---------------------------------------------------------------------------

def steering_section(md, data):
    annots = ordered(data)
    judge_rows = data[annots[0]]
    md += ["## Steering: agreement with the GPT-OSS-120B judge", "",
           "Gated targets only. label = 6-way dominant emotion; hit = label equals the steered emotion.", "",
           "| annotator | n | label agree | label κ | hit agree | hit κ |", "|---|---|---|---|---|---|"]
    for a in annots:
        rs = [r for r in data[a] if r["lang"] not in GATED_OUT.get(r["model"], set())]
        g = [top(r["answers"]["emotion"]["probabilities"]) for r in rs]
        j = [r["judge_emotion"] if r["judge_emotion"] in STEER_OPTIONS else "other" for r in rs]
        hg = [x == r["steered"] for x, r in zip(g, rs) if r["steered"]]
        hj = [y == r["steered"] for y, r in zip(j, rs) if r["steered"]]
        md.append(f"| {ANNOT_LABEL.get(a, a)} | {len(rs)} | {fmt(mean([float(x == y) for x, y in zip(g, j)]))} | "
                  f"{fmt(cohen_kappa(g, j))} | {fmt(mean([float(x == y) for x, y in zip(hg, hj)]))} | {fmt(cohen_kappa(hg, hj))} |")
    md.append("")

    # LangCal - Raw per model and rater
    rng = random.Random(0)

    def per_lang_hits(rows, who):
        d = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["condition"] != "cross" or r["lang"] in GATED_OUT.get(r["model"], set()):
                continue
            if who == "judge":
                lab = r["judge_emotion"] if r["judge_emotion"] in STEER_OPTIONS else "other"
            else:
                lab = top(r["answers"]["emotion"]["probabilities"])
            d[(r["model"], r["arm"])][r["lang"]].append(float(lab == r["steered"]))
        return d

    def mbl(dl):
        return mean([mean(v) for v in dl.values()])

    def diff_ci(L, R):
        out = []
        for _ in range(2000):
            rl = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in L.items()}
            rr = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in R.items()}
            out.append(mbl(rl) - mbl(rr))
        out.sort()
        return mbl(L) - mbl(R), out[50], out[1949]

    raters = [("judge", judge_rows)] + [(a, data[a]) for a in annots]
    hits = {w: per_lang_hits(rows, w) for w, rows in raters}
    models = [m for m in MODEL_LABEL if any(k[0] == m for k in hits["judge"])]
    md += ["## Steering: LangCal − Raw cross-language hit rate under each rater", "",
           "Mean over each model's gated targets; brackets are 95% bootstrap intervals over prompts within language. "
           "The two arms were sampled independently, so the comparison is unpaired.", "",
           "| model | " + " | ".join("GPT-OSS judge" if w == "judge" else ANNOT_LABEL.get(w, w) for w, _ in raters) + " |",
           "|---|" + "---|" * len(raters)]
    for m in models:
        cells = []
        for w, _ in raters:
            L, R = hits[w].get((m, "LangCal")), hits[w].get((m, "Raw"))
            if not L or not R:
                cells.append("—")
                continue
            d, lo, hi = diff_ci(L, R)
            cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        md.append(f"| {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")
    md += ["", "| model | arm | " + " | ".join("judge" if w == "judge" else w for w, _ in raters) + " |",
           "|---|---|" + "---|" * len(raters)]
    for m in models:
        for arm in ("LangCal", "Raw"):
            md.append(f"| {MODEL_LABEL[m]} | {arm} | " +
                      " | ".join(fmt(mbl(hits[w][(m, arm)]) if hits[w].get((m, arm)) else float('nan')) for w, _ in raters) + " |")
    md.append("")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "glide_runs"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.runs, "compare", "report.md")
    md = ["# Decision-model annotators: stimulus and judge validation", ""]
    gem = collect(os.path.join(args.runs, "stories_full"))
    gpt = collect(os.path.join(args.runs, "stories_gpt"))
    steer = collect(os.path.join(args.runs, "steering_full"))
    md.append("Annotators found: stories (Gemma) " + ", ".join(f"{a} ({len(v)})" for a, v in gem.items())
              + "; stories (GPT-OSS) " + ", ".join(f"{a} ({len(v)})" for a, v in gpt.items())
              + "; steering " + ", ".join(f"{a} ({len(v)})" for a, v in steer.items()) + ".")
    md.append("")
    gm = gp = None
    if gem:
        md += ["## Stimuli written by Gemma-4-31B (the paper's stimuli)", ""]
        gm = stories_section(md, "Gemma stimuli", gem)
    if gpt:
        md += ["## Stimuli written by GPT-OSS-120B (no neutral condition)", ""]
        gp = stories_section(md, "GPT-OSS stimuli", gpt)
    if gm and gp:
        same_family_section(md, gm, gp)
    if steer:
        steering_section(md, steer)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
