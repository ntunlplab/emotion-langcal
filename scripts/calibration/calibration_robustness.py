#!/usr/bin/env python3
"""Does LangCal depend on a balanced, transductive calibration set?

Reuses the saved probes of the cross-lingual probing run (no retraining): for every
training language, the direct probe (center=none) and the LangCal probe
(center=language_mean, trained on mean-centred source activations). Only the way the
TARGET-language mean is estimated changes:

  full          mean of the full, balanced evaluation split (the paper's setting)
  n=K           mean of K random evaluation narratives (balanced in expectation)
  k_emotions=K  mean of the evaluation narratives of K random emotions only
  zipf          mean of a long-tailed sample (weights ~ 1/rank over a random emotion order)
  neg_only      mean of the negative-valence narratives only (extreme skew)
  indep         mean of 2,000 random narratives of the target language's TRAIN split
                (unlabelled; topics disjoint from the evaluation topics), i.e. an
                independent calibration set
  imb_eval      the evaluation set itself is long-tailed (zipf); the mean is estimated
                on that same skewed set and macro-F1 is computed on it (realistic
                transductive use). Direct transfer is scored on the same skewed sets.

Every other condition is scored on the full balanced evaluation split. Reported: the
median over cross-language pairs of the per-pair median macro-F1 over the evaluated
layers (as in Table 1, but on a subset of layers). Not reported in the paper; Table 12 comes
from calibration_shift_sweep.py.

    python scripts/calibration/calibration_robustness.py --model Ministral-3-14B-Instruct-2512-BF16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.emotion_metadata import EMOTION_METADATA  # noqa: E402
from src.probing import load_split_data  # noqa: E402

LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
# Probe (training) languages of the calibration analyses in the paper (Table 12): all but
# Pashto, whose probes were added to the probing run later. All 14 are test languages.
PAPER_TRAIN_LANGS = [l for l in LANGS if l != "ps"]


def resolve_train_langs(pdir, spec):
    """Training languages from a comma list or 'all' (every language of the probing run),
    keeping only those with saved probes under pdir/probes."""
    run_langs = json.load(open(pdir / "run_config.json"))["languages"]
    wanted = run_langs if spec == "all" else [l.strip() for l in spec.split(",") if l.strip()]
    unknown = [l for l in wanted if l not in LANGS]
    if unknown:
        raise SystemExit(f"unknown training language(s): {unknown}")
    have = [l for l in wanted if l in run_langs and any((pdir / "probes").glob(f"train-{l}_*"))]
    missing = [l for l in wanted if l not in have]
    if missing:
        raise SystemExit(f"no saved probes for training language(s) {missing} in {pdir}; "
                         "run scripts/run_probing.sh first")
    return have


def load_probe(pdir, train_lang, layer, center):
    stem = f"train-{train_lang}_layer-{layer}_norm-standardize_center-{center}"
    clf = joblib.load(pdir / "probes" / f"{stem}.joblib")
    pre = joblib.load(pdir / "preprocessors" / f"{stem}.joblib")
    # the probe predicts class indices; label_classes maps them back to emotion names
    clf.label_classes_ = np.asarray(pre["label_classes"])
    return clf, pre["scaler"]


def macro_f1(clf, scaler, X, y, mu=None):
    Z = X - mu if mu is not None else X
    pred = clf.predict(scaler.transform(Z))
    if pred.dtype.kind in "iu":
        pred = clf.label_classes_[pred]
    return f1_score(y, pred, average="macro", labels=sorted(set(y)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Ministral-3-14B-Instruct-2512-BF16")
    ap.add_argument("--probing_dir", default=None)
    ap.add_argument("--layer_step", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--indep_n", type=int, default=2000, help="train-split rows used for the independent mean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--train_languages", default=",".join(PAPER_TRAIN_LANGS),
                    help="probe languages, comma list or 'all' (default: the 13 of Table 12, no ps)")
    a = ap.parse_args()
    pdir = Path(a.probing_dir or ROOT / "outputs" / "cross_language" / a.model / "probing")  # run_probing.sh output
    train_langs = resolve_train_langs(pdir, a.train_languages)
    rng = np.random.default_rng(a.seed)

    # data: evaluation (valid) and independent calibration (train) splits
    # Read each activation file sequentially once and keep only the evaluated layers
    # (strided mmap reads of single layers are I/O-bound on NFS).
    n_layers = load_split_data("en", a.model, "valid", ROOT / "outputs")[0].shape[1]
    lo, hi = int(np.ceil(0.2 * (n_layers - 1))), int(np.floor(0.8 * (n_layers - 1)))
    layers = list(range(lo, hi + 1, a.layer_step))
    valid, train = {}, {}
    for l in LANGS:
        try:
            Xv, yv, _ = load_split_data(l, a.model, "valid", ROOT / "outputs")
            Xt, _, _ = load_split_data(l, a.model, "train", ROOT / "outputs")
        except FileNotFoundError:
            continue
        Xv = np.load(Xv.filename)[:, layers, :]           # full sequential read, then slice
        keep = np.sort(rng.choice(Xt.shape[0], size=min(a.indep_n, Xt.shape[0]), replace=False))
        Xt = np.asarray(np.load(Xt.filename, mmap_mode="r")[keep][:, layers, :])
        valid[l], train[l] = (Xv, np.array(yv)), Xt
        print(f"  loaded {l}", flush=True)
    LIDX = {layer: i for i, layer in enumerate(layers)}
    print(f"{a.model}: train langs {train_langs}, test langs {list(valid)}, layers {layers}", flush=True)

    emos = sorted(set(valid["en"][1]))
    neg = [e for e in emos if EMOTION_METADATA[e]["valence"] == "negative"]

    # precompute calibration index sets per target language (shared across sources and layers)
    def zipf_idx(y, size):
        order = rng.permutation(emos)
        w = {e: 1.0 / (r + 1) for r, e in enumerate(order)}
        p = np.array([w[e] for e in y]); p /= p.sum()
        return rng.choice(len(y), size=size, replace=False, p=p)

    calib = {}  # (cond, rep, lang) -> index array into valid, or "indep" / None
    conds = ["full", "indep"]
    for K in (20, 50, 100, 200):
        conds.append(f"n={K}")
    for K in (2, 5, 10):
        conds.append(f"k_emotions={K}")
    conds += ["zipf", "neg_only"]
    for l, (_, y) in valid.items():
        for r in range(a.repeats):
            for K in (20, 50, 100, 200):
                calib[(f"n={K}", r, l)] = rng.choice(len(y), size=K, replace=False)
            for K in (2, 5, 10):
                keep = set(rng.choice(emos, size=K, replace=False))
                calib[(f"k_emotions={K}", r, l)] = np.flatnonzero([e in keep for e in y])
            calib[("zipf", r, l)] = zipf_idx(y, 400)
            calib[("imb_eval", r, l)] = zipf_idx(y, 600)
        calib[("neg_only", 0, l)] = np.flatnonzero([e in neg for e in y])

    # results[cond][(src, tgt)] -> list over layers of F1 (averaged over repeats)
    res = {c: {} for c in ["direct", "direct_imb_eval", "imb_eval"] + conds}
    for layer in layers:
        li = LIDX[layer]
        Xv = {l: np.asarray(v[0][:, li, :], dtype=np.float64) for l, v in valid.items()}
        mu_full = {l: X.mean(0) for l, X in Xv.items()}
        mu_ind = {l: np.asarray(train[l][:, li, :], dtype=np.float64).mean(0) for l in valid}
        for src in train_langs:
            clf_d, sc_d = load_probe(pdir, src, layer, "none")
            clf_c, sc_c = load_probe(pdir, src, layer, "language_mean")
            for tgt, X in Xv.items():
                if tgt == src:
                    continue
                y = valid[tgt][1]
                key = (src, tgt)
                res["direct"].setdefault(key, []).append(macro_f1(clf_d, sc_d, X, y))
                res["full"].setdefault(key, []).append(macro_f1(clf_c, sc_c, X, y, mu_full[tgt]))
                res["indep"].setdefault(key, []).append(macro_f1(clf_c, sc_c, X, y, mu_ind[tgt]))
                for c in conds:
                    if c in ("full", "indep"):
                        continue
                    reps = [0] if c == "neg_only" else range(a.repeats)
                    f = [macro_f1(clf_c, sc_c, X, y, X[calib[(c, r, tgt)]].mean(0)) for r in reps]
                    res[c].setdefault(key, []).append(float(np.mean(f)))
                fi, fd = [], []
                for r in range(a.repeats):
                    idx = calib[("imb_eval", r, tgt)]
                    fi.append(macro_f1(clf_c, sc_c, X[idx], y[idx], X[idx].mean(0)))
                    fd.append(macro_f1(clf_d, sc_d, X[idx], y[idx]))
                res["imb_eval"].setdefault(key, []).append(float(np.mean(fi)))
                res["direct_imb_eval"].setdefault(key, []).append(float(np.mean(fd)))
        print(f"  layer {layer} done", flush=True)

    summary = {c: float(np.median([np.median(v) for v in d.values()])) for c, d in res.items() if d}
    out = Path(a.out or ROOT / "analysis" / "robustness" / f"calibration_robustness_{a.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "layers": layers, "train_langs": train_langs, "test_langs": list(valid),
               "repeats": a.repeats, "median_macro_f1": summary,
               "n_pairs": len(res["direct"])}, open(out, "w"), indent=2)
    base, full = summary["direct"], summary["full"]
    print(f"\nmedian cross-language macro-F1 over {len(res['direct'])} pairs, layers {layers}")
    for c, v in summary.items():
        rec = (v - base) / (full - base) if c not in ("direct", "direct_imb_eval", "imb_eval") and full != base else float("nan")
        print(f"  {c:16s} {v:.3f}   share of LangCal gain kept: {rec:.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
