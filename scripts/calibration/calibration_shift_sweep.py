#!/usr/bin/env python3
"""LangCal under label-distribution shift of the evaluation set.

"Realistic" class distributions are not defined, so we sweep a family of them. For each
target language and each distribution, an evaluation set of --size narratives is drawn
from the target's held-out split with the given class weights (weighted sampling without
replacement; every split has 100 narratives per emotion, so the realised skew is reported
as the effective number of emotions, exp(entropy)). On that set we score, with the saved
probes (no retraining):

  direct        no calibration
  langcal_self  LangCal with the mean of the shifted evaluation set itself (transductive)
  langcal_ind   LangCal with the mean of an independent unlabelled set (2,000 random
                training-split narratives of the target language; topics disjoint)

Distributions: uniform; head-heavy, where four emotions hold 50 / 70 / 90% of the set
and the other 16 share the rest, with the basic emotions happy, sad, angry and afraid as
the head (top4_*) or four random emotions (rtop4_*); Zipf with exponent 0.5 / 1 / 1.5
over a random emotion order; 80% negative-valence; 80% positive-valence; one emotion at 50%. Reported: median over
cross-language pairs of the per-pair median macro-F1 over layers, averaged over repeats.

Training (probe) languages default to the 13 of the paper's Table 12 (all but Pashto, whose
probes were added to the probing run later); every one of the 14 languages is a test language,
so the table is the median over 13 x 13 = 169 pairs. --train_languages all uses all 14
(182 pairs), which shifts every value by up to about 0.03.

    python scripts/calibration/calibration_shift_sweep.py                   # Table 12
    # two experience-sampling distributions, not reported in the paper
    python scripts/calibration/calibration_shift_sweep.py --dists uniform,everyday_direct,everyday_near --tag _everyday
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_robustness import LANGS, PAPER_TRAIN_LANGS, load_probe, macro_f1, resolve_train_langs  # noqa: E402
from src.emotion_metadata import EMOTION_METADATA  # noqa: E402
from src.probing import load_split_data  # noqa: E402


HEAD = ("happy", "sad", "angry", "afraid")

# Everyday-life emotion frequencies from experience sampling (Trampe, Quoidbach & Taquet,
# 2015, PLoS ONE, Table 2; 11,572 people, 65,721 reports; % of moments the emotion was felt).
TRAMPE = {"joy": 35, "love": 30, "anxiety": 29, "satisfaction": 27, "alertness": 24, "hope": 22,
          "sadness": 20, "amusement": 16, "pride": 13, "disgust": 11, "anger": 10, "gratitude": 9,
          "guilt": 5, "fear": 5, "awe": 5, "offense": 5, "embarrassment": 5, "contempt": 1}
# direct one-to-one matches with our inventory
EVERYDAY_DIRECT = {"happy": "joy", "loving": "love", "anxious": "anxiety", "hopeful": "hope",
                   "sad": "sadness", "proud": "pride", "angry": "anger", "grateful": "gratitude",
                   "guilty": "guilt", "afraid": "fear"}
# plus the closest item for the other ten
EVERYDAY_NEAR = dict(EVERYDAY_DIRECT, calm="satisfaction", nervous="anxiety", gloomy="sadness",
                     brooding="sadness", hostile="anger", exasperated="anger", blissful="joy",
                     enthusiastic="joy", reflective="sadness", desperate="fear")


def weights_for(dist, emos, rng):
    order = list(rng.permutation(emos))
    neg = {e for e in emos if EMOTION_METADATA[e]["valence"] == "negative"}
    if dist == "uniform":
        return {e: 1.0 for e in emos}
    if dist.startswith("zipf"):
        s = float(dist.split("_")[1])
        return {e: 1.0 / (r + 1) ** s for r, e in enumerate(order)}
    if dist in ("neg80", "pos80"):
        major = neg if dist == "neg80" else set(emos) - neg
        minor = set(emos) - major
        return {e: (0.8 / len(major) if e in major else 0.2 / len(minor)) for e in emos}
    if dist.startswith("top4"):
        # head-heavy: four emotions share `pct`% of the data, the other 16 share the rest.
        # "top4_*" puts the basic emotions first (happy, sad, angry, afraid); "rtop4_*"
        # picks the four at random, to show the result does not hinge on which four.
        pct = int(dist.split("_")[1]) / 100
        head = HEAD if dist.startswith("top4") else order[:4]
        return {e: (pct / 4 if e in head else (1 - pct) / (len(emos) - 4)) for e in emos}
    if dist.startswith("rtop4"):
        pct = int(dist.split("_")[1]) / 100
        head = order[:4]
        return {e: (pct / 4 if e in head else (1 - pct) / (len(emos) - 4)) for e in emos}
    if dist == "everyday_direct":       # unmatched emotions get the smallest matched rate (5%)
        return {e: float(TRAMPE[EVERYDAY_DIRECT[e]]) if e in EVERYDAY_DIRECT else 5.0 for e in emos}
    if dist == "everyday_near":
        return {e: float(TRAMPE[EVERYDAY_NEAR[e]]) for e in emos}
    if dist == "one50":
        return {e: (0.5 if e == order[0] else 0.5 / (len(emos) - 1)) for e in emos}
    raise ValueError(dist)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Ministral-3-14B-Instruct-2512-BF16")
    ap.add_argument("--layers", default="12,20,28")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--indep_n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dists", default=None, help="comma list; default = all")
    ap.add_argument("--tag", default="", help="suffix for the output json")
    ap.add_argument("--train_languages", default=",".join(PAPER_TRAIN_LANGS),
                    help="probe languages, comma list or 'all' (default: the 13 of Table 12, no ps)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pdir = ROOT / "outputs" / "cross_language" / a.model / "probing"  # run_probing.sh output
    train_langs = resolve_train_langs(pdir, a.train_languages)
    layers = [int(x) for x in a.layers.split(",")]
    # Table 12 was drawn with this list (the random draws depend on its order); the two
    # "everyday" distributions are not in the paper and are run separately (see the docstring).
    dists = ["uniform", "top4_50", "top4_70", "top4_90", "rtop4_50", "rtop4_70", "rtop4_90",
             "zipf_0.5", "zipf_1", "zipf_1.5", "neg80", "pos80", "one50"]
    if a.dists:
        dists = a.dists.split(",")

    valid, indep = {}, {}
    for l in LANGS:
        try:
            Xv, yv, _ = load_split_data(l, a.model, "valid", ROOT / "outputs")
            Xt, _, _ = load_split_data(l, a.model, "train", ROOT / "outputs")
        except FileNotFoundError:
            continue
        valid[l] = (np.load(Xv.filename)[:, layers, :], np.array(yv))
        keep = np.sort(rng.choice(Xt.shape[0], size=min(a.indep_n, Xt.shape[0]), replace=False))
        indep[l] = np.asarray(np.load(Xt.filename, mmap_mode="r")[keep][:, layers, :]).mean(0)
        print(f"  loaded {l}", flush=True)
    emos = sorted(set(valid["en"][1]))

    # evaluation index sets per (dist, repeat, target), shared across sources and layers
    idx, eff = {}, {d: [] for d in dists}
    for d in dists:
        for r in range(a.repeats):
            for l, (_, y) in valid.items():
                w = weights_for(d, emos, rng)
                p = np.array([w[e] for e in y]); p /= p.sum()
                ii = rng.choice(len(y), size=a.size, replace=False, p=p)
                idx[(d, r, l)] = ii
                c = np.bincount([emos.index(e) for e in y[ii]], minlength=len(emos)) / a.size
                c = c[c > 0]
                eff[d].append(float(np.exp(-(c * np.log(c)).sum())))

    res = {(d, m): {} for d in dists for m in ("direct", "langcal_self", "langcal_ind")}
    for li, layer in enumerate(layers):
        for src in train_langs:
            clf_d, sc_d = load_probe(pdir, src, layer, "none")
            clf_c, sc_c = load_probe(pdir, src, layer, "language_mean")
            for tgt, (X, y) in valid.items():
                if tgt == src:
                    continue
                Xl = np.asarray(X[:, li, :], dtype=np.float64)
                mu_ind = indep[tgt][li].astype(np.float64)
                for d in dists:
                    f = {"direct": [], "langcal_self": [], "langcal_ind": []}
                    for r in range(a.repeats):
                        ii = idx[(d, r, tgt)]
                        Xs, ys = Xl[ii], y[ii]
                        f["direct"].append(macro_f1(clf_d, sc_d, Xs, ys))
                        f["langcal_self"].append(macro_f1(clf_c, sc_c, Xs, ys, Xs.mean(0)))
                        f["langcal_ind"].append(macro_f1(clf_c, sc_c, Xs, ys, mu_ind))
                    for m, v in f.items():
                        res[(d, m)].setdefault((src, tgt), []).append(float(np.mean(v)))
        print(f"  layer {layer} done", flush=True)

    summary = {d: {m: float(np.median([np.median(v) for v in res[(d, m)].values()]))
                   for m in ("direct", "langcal_self", "langcal_ind")} for d in dists}
    print(f"\n{a.model}: median cross-language macro-F1 ({len(res[(dists[0], 'direct')])} pairs, layers {layers}, "
          f"eval size {a.size}, {a.repeats} repeats)")
    print(f"{'distribution':10s} {'eff.#emo':>8s} {'direct':>7s} {'LC-self':>8s} {'LC-ind':>7s}")
    for d in dists:
        s = summary[d]
        print(f"{d:10s} {np.mean(eff[d]):8.1f} {s['direct']:7.3f} {s['langcal_self']:8.3f} {s['langcal_ind']:7.3f}")
    out = ROOT / "analysis" / "robustness" / f"calibration_shift_sweep_{a.model}{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "layers": layers, "size": a.size, "repeats": a.repeats,
               "effective_n_emotions": {d: float(np.mean(v)) for d, v in eff.items()},
               "median_macro_f1": summary}, open(out, "w"), indent=2)
    print("->", out)


if __name__ == "__main__":
    main()
