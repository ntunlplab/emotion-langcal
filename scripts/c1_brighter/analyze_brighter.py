#!/usr/bin/env python3
"""C1 step 3: read human-written BRIGHTER emotion with probes and directions learned on
our synthetic narratives, with and without LangCal.

For each steering model, training language t (all 14 synthetic languages), middle layer
(relative depth 0.2-0.8), and BRIGHTER language s (7):

Read-outs (the four BRIGHTER categories that map onto core-20: anger->angry,
fear->afraid, joy->happy, sadness->sad):
  probe   the saved synthetic 20-way probe (center none, standardized), restricted to
          the logits of the four mapped classes. No retraining.
  vector  cosine between the (calibrated) activation and the synthetic emotion
          directions of language t (RQ1 vectors at that layer). No supervision at all.
Calibration of the BRIGHTER activation x of language s:
  direct          x minus the training language's synthetic mean (probe: its scaler mean)
  langcal         x minus the mean of language s's BRIGHTER texts (unlabeled, all rows)
  langcal_synth   x minus the mean of language s's synthetic narratives (genre mismatch)
Metrics on s:
  auroc     per category one-vs-rest AUROC on all rows (multi-label gold), softmax over the
            four mapped scores; macro over the four. Chance 0.5.
  f1        4-way macro-F1 on rows with exactly one of the four labels. Chance ~0.25
            under balanced classes (classes are imbalanced, hence macro averaging).
  bacc      4-way balanced accuracy on the same rows. Chance 0.25.
Each (t, s) is summarized by its median over layers, then by the median over the 7
within-language (t = s) and 91 cross-language (t != s) pairs.
Ceiling: a probe trained on BRIGHTER itself (5-fold CV within s, middle layer).

    python scripts/c1_brighter/analyze_brighter.py --models all
    python scripts/c1_brighter/analyze_brighter.py --models all --act_suffix skip1   # first token dropped

--act_suffix reads activations.<suffix>.npy / ids.<suffix>.json and writes to
analysis/brighter_c1/<suffix>/. skip1 drops position 0 from the mean pool: that position
is an attention sink whose activation dominates short texts (pooled norm ~ 1/length).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
BR_LANGS = ["en", "zh", "de", "es", "pt", "sw", "yo"]
CATS = ["anger", "fear", "joy", "sadness"]
MAP4 = {"anger": "angry", "fear": "afraid", "joy": "happy", "sadness": "sad"}
PROBE_ROOT = {"Ministral-3-14B-Instruct-2512-BF16": "outputs", "Qwen2.5-7B-Instruct": "outputs",
              "gemma-4-E4B-it": "outputs", "Qwen3-8B": "outputs"}
OUT = os.path.join(ROOT, "analysis", "brighter_c1")


def macro_f1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    pr = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rc = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(tp), where=(pr + rc) > 0)
    present = cm.sum(1) > 0
    return float(f[present].mean()), float(rc[present].mean())


def score_metrics(S, Y, single, ysingle):
    """S: (n, 4) scores; Y: (n, 4) multi-hot gold; single: mask of single-label rows."""
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    aucs = [roc_auc_score(Y[:, j], P[:, j]) for j in range(4) if 0 < Y[:, j].sum() < len(Y)]
    f1, bacc = macro_f1(ysingle, np.argmax(S[single], 1), 4)
    return float(np.mean(aucs)), f1, bacc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--act_suffix", default="")
    args = ap.parse_args()
    models = list(PROBE_ROOT) if args.models == "all" else args.models.split(",")
    global OUT
    sfx = f".{args.act_suffix}" if args.act_suffix else ""
    if args.act_suffix:
        OUT = os.path.join(OUT, args.act_suffix)
    os.makedirs(OUT, exist_ok=True)
    outliers = []
    summary, ceilings = [], []
    for tag in models:
        t0 = time.time()
        pdir = os.path.join(ROOT, PROBE_ROOT[tag], "cross_language", tag, "probing")
        res = pd.read_csv(os.path.join(pdir, "results_layerwise.csv"), usecols=["layer", "relative_depth"])
        layers = sorted(res[(res.relative_depth >= 0.2) & (res.relative_depth <= 0.8)].layer.unique())
        # ---- BRIGHTER activations and labels
        BX, BY, single, ysingle = {}, {}, {}, {}
        for s in BR_LANGS:
            d = os.path.join(ROOT, "outputs_brighter", s, "activations", tag)
            ids = json.load(open(os.path.join(d, f"ids{sfx}.json")))
            lab = json.load(open(os.path.join(ROOT, "outputs_brighter", s, "stories", "brighter_labels.json")))
            A = np.load(os.path.join(d, f"activations{sfx}.npy"), mmap_mode="r")
            BX[s] = np.asarray(A[:, layers, :], dtype=np.float32)
            nrm = np.linalg.norm(BX[s][:, len(layers) // 2, :], axis=1)
            outliers.append({"model": tag, "lang": s, "rows": len(nrm),
                             "over_5x_median_norm": int((nrm > 5 * np.median(nrm)).sum()),
                             "max_over_median": float(nrm.max() / np.median(nrm))})
            BY[s] = np.array([[lab[i][c] for c in CATS] for i in ids])
            single[s] = BY[s].sum(1) == 1
            ysingle[s] = np.argmax(BY[s][single[s]], 1)
        # ---- synthetic means (genre-mismatch control) and synthetic directions
        SM, VEC = {}, {}
        for s in TRAIN_LANGS:
            d = os.path.join(ROOT, "outputs", s, "activations", tag)
            if s in BR_LANGS:
                A = np.load(os.path.join(d, "activations.valid.npy"), mmap_mode="r")
                SM[s] = np.asarray(A[:, layers, :], dtype=np.float64).mean(0)
            v = pickle.load(open(os.path.join(ROOT, "outputs", s, "vectors", tag, "emotion_vectors.pkl"), "rb"))
            vbl, vl = v["vectors_by_layer"], list(v["layers"])      # emotion -> (n_layers, d)
            VEC[s] = {L: np.stack([np.asarray(vbl[MAP4[c]][vl.index(L)]) for c in CATS]) for L in layers}
        print(f"== {tag}: {len(layers)} layers, loaded in {time.time() - t0:.0f}s", flush=True)
        rows = []
        for t in TRAIN_LANGS:
            for li, L in enumerate(layers):
                stem = f"train-{t}_layer-{L}_norm-standardize_center-none"
                clf = joblib.load(os.path.join(pdir, "probes", stem + ".joblib"))
                pre = joblib.load(os.path.join(pdir, "preprocessors", stem + ".joblib"))
                sc = pre["scaler"]
                classes = list(np.array(pre["label_classes"])[clf.classes_])
                idx = [classes.index(MAP4[c]) for c in CATS]
                W, b = clf.coef_[idx], clf.intercept_[idx]
                Ws = (W / sc.scale_).T
                V = VEC[t][L] / np.linalg.norm(VEC[t][L], axis=1, keepdims=True)
                for s in BR_LANGS:
                    X = BX[s][:, li, :].astype(np.float64)
                    Z = X @ Ws
                    shifts = {"direct": sc.mean_, "langcal": X.mean(0), "langcal_synth": SM[s][li]}
                    rec = {"train": t, "test": s, "layer": L}
                    for name, m in shifts.items():
                        a, f, ba = score_metrics(Z - m @ Ws + b, BY[s], single[s], ysingle[s])
                        rec.update({f"probe_{name}_auroc": a, f"probe_{name}_f1": f, f"probe_{name}_bacc": ba})
                        Xc = X - m
                        Sv = (Xc @ V.T) / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
                        a, f, ba = score_metrics(Sv * 20.0, BY[s], single[s], ysingle[s])
                        rec.update({f"vector_{name}_auroc": a, f"vector_{name}_f1": f, f"vector_{name}_bacc": ba})
                    rows.append(rec)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(OUT, f"{tag}_layerwise.csv"), index=False)
        pair = df.groupby(["train", "test"]).median(numeric_only=True).drop(columns="layer").reset_index()
        pair.to_csv(os.path.join(OUT, f"{tag}_pairs.csv"), index=False)
        for kind, sub in (("within", pair[pair.train == pair.test]), ("cross", pair[pair.train != pair.test])):
            rec = {"model": tag, "pairs": kind, "n": len(sub)}
            for c in pair.columns[2:]:
                rec[c] = float(sub[c].median())
            for ro in ("probe", "vector"):
                for met in ("auroc", "f1"):
                    rec[f"{ro}_{met}_improved"] = int((sub[f"{ro}_langcal_{met}"] > sub[f"{ro}_direct_{met}"]).sum())
            summary.append(rec)
        # ---- ceiling: supervised probe on BRIGHTER itself, middle layer, 5-fold CV
        mid = len(layers) // 2
        for s in BR_LANGS:
            X = BX[s][:, mid, :].astype(np.float64)
            Xs, ys = X[single[s]], ysingle[s]
            pred = np.zeros(len(ys), int)
            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            for tr, te in skf.split(Xs, ys):
                scl = StandardScaler().fit(Xs[tr])
                m = LogisticRegression(max_iter=2000, C=1.0).fit(scl.transform(Xs[tr]), ys[tr])
                pred[te] = m.predict(scl.transform(Xs[te]))
            f1, bacc = macro_f1(ys, pred, 4)
            ceilings.append({"model": tag, "lang": s, "layer": layers[mid], "ceiling_f1": f1, "ceiling_bacc": bacc,
                             "n_single": int(len(ys)), "class_counts": json.dumps(np.bincount(ys, minlength=4).tolist())})
        print(f"   done in {time.time() - t0:.0f}s", flush=True)
        # one file per model, so several models can run as parallel processes
        pd.DataFrame([r for r in summary if r["model"] == tag]).to_csv(
            os.path.join(OUT, f"summary_{tag}.csv"), index=False)
        pd.DataFrame([r for r in ceilings if r["model"] == tag]).to_csv(
            os.path.join(OUT, f"ceilings_{tag}.csv"), index=False)
        pd.DataFrame([r for r in outliers if r["model"] == tag]).to_csv(
            os.path.join(OUT, f"norm_outliers_{tag}.csv"), index=False)


if __name__ == "__main__":
    main()
