#!/usr/bin/env python3
"""Build the alternative steering directions of the emotion-specificity experiment.

The question is what LangCal captures: a distinct emotion, valence, or only the
absence of a general emotional signal. Each alternative below is written as a vector
file with the layout of scripts/followup/03_compute_vectors.py, under a method name of
its own, so scripts/followup/07_steering_causal.py can inject it unchanged through
--vector_method. Every direction is unit norm, as the Raw and LangCal ones are, so one
alpha gives all of them the same intervention size.

    common_only    every emotion -> the mean Raw direction, i.e. the component LangCal
                   removes (mu_all - mu_neutral). Carries no emotion identity.
    valence_pc1    every emotion -> +PC1 or -PC1 of the LangCal inventory, by the sign of
                   that emotion's own PC1 score. Carries valence and nothing finer.
    ec_valresid    LangCal direction with its PC1 component projected out. Carries what
                   LangCal has beyond valence.
    pair_contrast  for each emotion of a near-synonym pair (A, B): mean(A) - mean(B).
                   The direct contrastive direction; identical under Raw and LangCal
                   because the common component cancels.

PC1 is taken per language from that language's own 20 LangCal directions (centred),
oriented so that `happy` scores positive. The per-emotion PC1 scores are stored in the
file's metadata and printed.

Reads emotion_vectors.{topic_paired,emotion_centered}.trainonly.pkl at the target layer
the files were built for; CPU only, no model.

    python scripts/followup/_build_specificity_vectors.py --family ministral --scale large \
        --variant instruct --languages en,zh,fr,ar
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import pickle

import numpy as np

from src.common import get_model_families, resolve_model_id, vectors_path

METHODS = ("common_only", "valence_pc1", "ec_valresid", "pair_contrast")
# Disjoint nearest-neighbour pairs of the English LangCal inventory at L27 of
# Ministral-3 14B (cosine 0.97, 0.86, 0.81, 0.77, 0.77, 0.68).
PAIRS = [("anxious", "nervous"), ("angry", "hostile"), ("blissful", "happy"),
         ("brooding", "gloomy"), ("grateful", "loving"), ("afraid", "desperate")]


def unit(v):
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        raise ValueError("zero-norm direction")
    return (v / n).astype(np.float32)


def load(model_id, language, method):
    path = vectors_path(model_id, language, f"{method}.trainonly")
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/followup/03_compute_vectors.py first")
    with open(path, "rb") as f:
        p = pickle.load(f)
    layer = int(p["metadata"]["target_layer"])
    pos = [int(l) for l in p["layers"]].index(layer)
    raw = {e: np.asarray(p["raw_vectors_by_layer"][e][pos], dtype=np.float64)
           for e in p["metadata"]["emotions"]}
    for e, r in raw.items():   # the stored unit vector must be this raw vector, normalised
        c = float(np.asarray(p["vectors"][e], dtype=np.float64) @ r / np.linalg.norm(r))
        if c < 0.999:
            raise SystemExit(f"{path}: vectors[{e}] is not the normalised raw vector (cos {c:.4f})")
    return p, raw, layer


def build(model_id, language):
    ec_payload, ec_raw, layer = load(model_id, language, "emotion_centered")
    _, tp_raw, tp_layer = load(model_id, language, "topic_paired")
    if tp_layer != layer or set(tp_raw) != set(ec_raw):
        raise SystemExit(f"[{language}] topic_paired and emotion_centered files disagree")
    emotions = list(ec_payload["metadata"]["emotions"])
    ec = np.stack([unit(ec_raw[e]) for e in emotions]).astype(np.float64)

    common = unit(np.mean([tp_raw[e] for e in emotions], axis=0))
    centred = ec - ec.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    pc1 = vt[0]
    if "happy" in emotions and ec[emotions.index("happy")] @ pc1 < 0:
        pc1 = -pc1
    scores = {e: float(ec[i] @ pc1) for i, e in enumerate(emotions)}
    explained = float(s[0] ** 2 / (s ** 2).sum())

    out = {
        "common_only": {e: common for e in emotions},
        "valence_pc1": {e: unit(np.sign(scores[e]) * pc1) for e in emotions},
        "ec_valresid": {e: unit(ec[i] - scores[e] * pc1) for i, e in enumerate(emotions)},
        "pair_contrast": {},
    }
    for a, b in PAIRS:
        if a in ec_raw and b in ec_raw:
            out["pair_contrast"][a] = unit(ec_raw[a] - ec_raw[b])
            out["pair_contrast"][b] = unit(ec_raw[b] - ec_raw[a])

    for method, vecs in out.items():
        meta = dict(ec_payload["metadata"])
        meta.update(method=method, emotions=list(vecs), derived_from="emotion_centered.trainonly",
                    stored_all_layers=False, pc1_scores=scores, pc1_explained_variance=explained,
                    pairs=[list(p) for p in PAIRS] if method == "pair_contrast" else None)
        payload = {"vectors": vecs, "metadata": meta,
                   "activation_transform": ec_payload["activation_transform"],
                   "layers": [layer]}
        path = vectors_path(model_id, language, f"{method}.trainonly")
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"  wrote {path} ({len(vecs)} emotions)")

    cos = lambda u, v: float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    pos = sorted((e for e in emotions if scores[e] > 0), key=lambda e: -scores[e])
    neg = sorted((e for e in emotions if scores[e] <= 0), key=lambda e: scores[e])
    print(f"[{language}] L{layer}  PC1 explains {explained:.2f} of the LangCal inventory variance")
    print(f"    PC1 > 0: {', '.join(f'{e} {scores[e]:+.2f}' for e in pos)}")
    print(f"    PC1 < 0: {', '.join(f'{e} {scores[e]:+.2f}' for e in neg)}")
    print(f"    cos(common, PC1) = {cos(common, pc1):+.3f};  mean cos(LangCal, valence-removed) = "
          f"{np.mean([cos(ec[i], out['ec_valresid'][e]) for i, e in enumerate(emotions)]):.3f}")
    return pc1, common


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", default="ministral", choices=get_model_families())
    ap.add_argument("--scale", default="large")
    ap.add_argument("--variant", default="instruct")
    ap.add_argument("--languages", default="en,zh,fr,ar")
    args = ap.parse_args()
    model_id = resolve_model_id(args.scale, args.variant, args.family)["hf_id"]
    axes = {l: build(model_id, l) for l in [x.strip() for x in args.languages.split(",") if x.strip()]}
    if "en" in axes and len(axes) > 1:
        print("cosine to the English axis (PC1 / common): " + ", ".join(
            f"{l} {float(axes[l][0] @ axes['en'][0]):+.2f} / {float(axes[l][1] @ axes['en'][1]):+.2f}"
            for l in axes if l != "en"))


if __name__ == "__main__":
    main()
