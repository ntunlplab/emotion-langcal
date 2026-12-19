#!/usr/bin/env python3
"""Report for the 20-emotion steering specificity experiment (CPU, reads verdicts only).

Reads the judged runs written by scripts/followup/run_specificity.sh
(steering_generation_spec_<name>_nr_L27_sem200_<lang>/judged.jsonl) and, when present,
the judge-ceiling pseudo runs of _build_judge_ceiling_inputs.py. Every verdict comes from
the same 20-way question.

Sections, per target language:

  E1  Raw (topic_paired) vs LangCal (emotion_centered), all 20 emotions.
      exact hit      judge names the injected emotion
      cluster hit    judge names an emotion of the injected one's near-synonym cluster
      baseline       the same two rates on the no-intervention continuations, scored
                     against each emotion in turn and averaged (as in steering_tables.py)
      pair 2AFC      for a near-synonym pair (A, B): among continuations steered toward A
                     or B and judged A or B, the share judged as the injected one. 0.5 is
                     no discrimination. The same quantity on labelled stimulus stories is
                     the judge's ceiling.
      geometry       Spearman correlation, over emotion pairs, between how often steering
                     toward one is judged as the other and the cosine of the two English
                     directions; and between steering confusion and the judge's confusion
                     on labelled stories.
  E2  alternative directions: what the judge reads when the common component, the
      valence axis, a random direction, LangCal without its valence component, or a
      pairwise contrast is injected.

Near-synonym clusters are fixed in advance from geometry: single linkage on the cosine
of the English LangCal directions at --cluster_cos (default 0.7). Valence classes are the
signs of the English PC1 scores stored by _build_specificity_vectors.py.

    python scripts/followup/specificity_emo20_report.py
Writes analysis/<model_tag>/steering_specificity_emo20/{report.md, confusion_*.csv}.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.analysis_utils import analysis_dir, load_vectors
from src.common import resolve_emotions, resolve_model_id, short_model_tag, vectors_path

ALPHA = 0.1
E1_ARMS = [("Raw", "tp_emo20", "topic_paired"), ("LangCal", "ec_emo20", "emotion_centered")]


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]


def load_run(root, name, lang):
    """-> (steered rows by condition, baseline rows) or None if the run is not judged."""
    p = Path(root) / f"steering_generation_spec_{name}_nr_L27_sem200_{lang}" / "judged.jsonl"
    if name == "goldstories":
        p = Path(root) / f"steering_generation_spec_goldstories_{lang}" / "judged.jsonl"
    if not p.exists():
        return None
    by_cond = defaultdict(list)
    for r in read_jsonl(p):
        if r["condition"] in ("baseline", "gold") or float(r["alpha"]) == ALPHA:
            by_cond[r["condition"]].append(r)
    return by_cond


def confusion(rows, emotions):
    """rows -> (n_emotions x (n_emotions + 2)) row-normalised; last columns neutral, other."""
    cols = emotions + ["neutral", "other"]
    m = np.zeros((len(emotions), len(cols)))
    for r in rows:
        j = r.get("j_emotion")
        m[emotions.index(r["emotion"]), cols.index(j if j in cols else "other")] += 1
    return m / np.maximum(m.sum(axis=1, keepdims=True), 1)


def label_dist(rows, emotions):
    cols = emotions + ["neutral", "other"]
    c = Counter((r.get("j_emotion") if r.get("j_emotion") in cols else "other") for r in rows)
    return np.array([c[x] / max(len(rows), 1) for x in cols])


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def two_afc(rows, a, b):
    k = n = 0
    for r in rows:
        if r["emotion"] in (a, b) and r.get("j_emotion") in (a, b):
            n += 1
            k += r["j_emotion"] == r["emotion"]
    lo, hi = wilson(k, n)
    return (k / n if n else float("nan")), n, lo, hi


def clusters_from_cosine(emotions, cos, thr):
    parent = list(range(len(emotions)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(emotions)):
        for j in range(i + 1, len(emotions)):
            if cos[i, j] >= thr:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, e in enumerate(emotions):
        groups[find(i)].append(e)
    return {e: g for g in groups.values() for e in g}


def offdiag(m, n):
    """Symmetrised off-diagonal entries of the emotion block, upper triangle."""
    s = (m[:n, :n] + m[:n, :n].T) / 2
    return s[np.triu_indices(n, 1)]


def fmt_ci(v, n, lo, hi):
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}] (n={n})" if n else "n=0"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", default="ministral")
    ap.add_argument("--scale", default="large")
    ap.add_argument("--variant", default="instruct")
    ap.add_argument("--languages", default="en,zh,fr,ar")
    ap.add_argument("--cluster_cos", type=float, default=0.7)
    ap.add_argument("--analysis_root", default=None, help="override analysis/<model_tag> (testing)")
    args = ap.parse_args()
    model_id = resolve_model_id(args.scale, args.variant, args.family)["hf_id"]
    tag = short_model_tag(model_id)
    root = Path(args.analysis_root) if args.analysis_root else analysis_dir(tag)
    emotions = resolve_emotions("core20")
    n = len(emotions)
    iu = np.triu_indices(n, 1)

    vec = {m: load_vectors(model_id, "en", m, "trainonly")[1] for _, _, m in E1_ARMS}
    cos = {m: np.stack([v[e] for e in emotions]) @ np.stack([v[e] for e in emotions]).T for m, v in vec.items()}
    cluster = clusters_from_cosine(emotions, cos["emotion_centered"], args.cluster_cos)
    multi = sorted({tuple(g) for g in cluster.values() if len(g) > 1})
    with open(vectors_path(model_id, "en", "valence_pc1.trainonly"), "rb") as f:
        meta = pickle.load(f)["metadata"]
    pairs = [tuple(p) for p in (pickle.load(open(vectors_path(model_id, "en", "pair_contrast.trainonly"), "rb"))
                                ["metadata"]["pairs"])]
    positive = {e for e in emotions if meta["pc1_scores"][e] > 0}
    same_valence = lambda a, b: (a in positive) == (b in positive)

    out = ["# 20-emotion steering specificity", "",
           f"Model {tag}, alpha {ALPHA}, English directions, 100 openings per emotion; the judge "
           "chooses among the 20 emotions, neutral and other.", "",
           f"Near-synonym clusters (English LangCal cosine >= {args.cluster_cos}): "
           + "; ".join(", ".join(g) for g in multi) + ". The other emotions are singletons.", "",
           "Valence classes (sign of English PC1): positive = " + ", ".join(sorted(positive)) + "."]
    odir = root / "steering_specificity_emo20"
    odir.mkdir(parents=True, exist_ok=True)
    missing = []

    for lang in [l.strip() for l in args.languages.split(",") if l.strip()]:
        out += ["", f"## en -> {lang}", ""]
        gold = load_run(root, "goldstories", lang)
        gold_conf = confusion(gold["gold"], emotions) if gold else None
        if gold:
            out += [f"Judge ceiling on labelled stories: exact accuracy "
                    f"{np.diag(gold_conf[:, :n]).mean():.2f}.", ""]
        rows_by_arm, conf = {}, {}
        table = ["| Direction | exact hit | cluster hit | neutral | baseline exact | baseline cluster |",
                 "|---|---|---|---|---|---|"]
        for arm, name, _ in E1_ARMS:
            run = load_run(root, name, lang)
            if run is None:
                missing.append(f"{name}/{lang}")
                continue
            rows = rows_by_arm[arm] = run["cross"]
            c = conf[arm] = confusion(rows, emotions)
            ch = np.mean([sum(c[i, emotions.index(x)] for x in cluster[e]) for i, e in enumerate(emotions)])
            base = label_dist(run["baseline"], emotions)
            bch = np.mean([sum(base[emotions.index(x)] for x in cluster[e]) for e in emotions])
            table.append(f"| {arm} | {np.diag(c[:, :n]).mean():.2f} | {ch:.2f} | {c[:, n].mean():.2f} | "
                         f"{base[:n].mean():.2f} | {bch:.2f} |")
            with open(odir / f"confusion_{name}_{lang}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["injected"] + emotions + ["neutral", "other"])
                w.writerows([[e] + [f"{x:.4f}" for x in c[i]] for i, e in enumerate(emotions)])
        if not rows_by_arm:
            out.append("No judged E1 run yet.")
            continue
        out += table + ["", "Pair 2AFC (0.5 = the two emotions are not told apart):", "",
                        "| pair | " + " | ".join(rows_by_arm) + (" | labelled stories |" if gold else " |"),
                        "|---|" + "---|" * (len(rows_by_arm) + bool(gold))]
        for a, b in pairs:
            cells = [fmt_ci(*two_afc(rows_by_arm[arm], a, b)) for arm in rows_by_arm]
            if gold:
                cells.append(fmt_ci(*two_afc(gold["gold"], a, b)))
            out.append(f"| {a} / {b} | " + " | ".join(cells) + " |")
        out += ["", "Steering confusion against geometry (Spearman over the 190 emotion pairs):", ""]
        for arm, _, method in E1_ARMS:
            if arm not in conf:
                continue
            line = f"- {arm}: vs cosine of the English {arm} directions rho = " \
                   f"{spearmanr(offdiag(conf[arm], n), cos[method][iu]).statistic:+.2f}"
            if gold:
                line += f"; vs judge confusion on labelled stories rho = " \
                        f"{spearmanr(offdiag(conf[arm], n), offdiag(gold_conf, n)).statistic:+.2f}"
            out.append(line)

        # ---- E2 -------------------------------------------------------------------
        e2 = {k: load_run(root, k, lang) for k in ("common", "valence", "random", "valresid", "pair")}
        if not any(e2.values()):
            continue
        cols = emotions + ["neutral", "other"]
        top = lambda d: ", ".join(f"{cols[i]} {d[i]:.2f}" for i in np.argsort(-d)[:4])
        pos_idx = [emotions.index(e) for e in sorted(positive)]
        neg_idx = [i for i in range(n) if i not in pos_idx]
        out += ["", "Alternative directions. `positive` / `negative` are the shares judged as an emotion "
                "of that valence class.", "",
                "| injected | positive | negative | neutral | most frequent labels |", "|---|---|---|---|---|"]

        def add(label, rows):
            d = label_dist(rows, emotions)
            out.append(f"| {label} | {d[pos_idx].sum():.2f} | {d[neg_idx].sum():.2f} | {d[n]:.2f} | {top(d)} |")
        ref = next((r for r in e2.values() if r), None)
        add("no intervention", ref["baseline"])
        if e2["common"]:
            add("common component", e2["common"]["cross"])
        if e2["valence"]:
            for e, sign in (("happy", "+PC1"), ("sad", "-PC1")):
                add(f"valence axis {sign}", [r for r in e2["valence"]["cross"] if r["emotion"] == e])
        if e2["random"]:
            add("random direction", e2["random"]["random"])
        for key, label in (("valresid", "LangCal without valence"), ("pair", "pairwise contrast")):
            if not e2[key]:
                continue
            rows = e2[key]["cross"]
            emo_here = sorted({r["emotion"] for r in rows})
            hit = np.mean([r.get("j_emotion") == r["emotion"] for r in rows])
            within = [r for r in rows if r.get("j_emotion") in emotions and same_valence(r["j_emotion"], r["emotion"])]
            out += ["", f"{label} ({len(emo_here)} emotions): exact hit {hit:.2f}; among verdicts of the "
                    f"injected emotion's valence class, the share naming the injected emotion "
                    f"{np.mean([r['j_emotion'] == r['emotion'] for r in within]) if within else float('nan'):.2f} "
                    f"(n={len(within)})."]
            if "LangCal" in rows_by_arm:
                lc = [r for r in rows_by_arm["LangCal"] if r["emotion"] in emo_here]
                lw = [r for r in lc if r.get("j_emotion") in emotions and same_valence(r["j_emotion"], r["emotion"])]
                out.append(f"LangCal on the same emotions: exact hit "
                           f"{np.mean([r.get('j_emotion') == r['emotion'] for r in lc]):.2f}; within-valence share "
                           f"{np.mean([r['j_emotion'] == r['emotion'] for r in lw]) if lw else float('nan'):.2f}.")
            if key == "pair":
                out += ["", "| pair | pairwise contrast 2AFC |", "|---|---|"]
                out += [f"| {a} / {b} | {fmt_ci(*two_afc(rows, a, b))} |" for a, b in pairs]

    if missing:
        out += ["", "Not judged yet: " + ", ".join(missing)]
    (odir / "report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
