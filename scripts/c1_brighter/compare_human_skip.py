#!/usr/bin/env python3
"""Human-text robustness check, before and after dropping the first token from the pool.

The paper's human-text paragraph (EmpatheticDialogues) reports geometry agreement between
directions estimated from human text and from our synthetic stimuli, computed like the
cross-generator table (scripts/ci_report.py section D): unit directions at each set's own
target layer, mean direction removed and renormalized; cos = mean matched-emotion cosine;
null = 95th percentile of mismatched-emotion cosines; NN = emotions whose nearest
counterpart is themselves; RSA = Spearman between the two sets' pairwise distances.
Restricted to the emotions the human set covers.

This recomputes those numbers for the original trees (skip 0, when present) and the
re-extracted ones (outputs_human_*_skip1, Table 13 bottom), and puts the probe results of
15b_human_probe_scan.py side by side, so run it after 15b:

    python scripts/15b_human_probe_scan.py --tree_suffix _skip1     # Table 14
    python scripts/c1_brighter/compare_human_skip.py                # Table 13 bottom
"""
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = ["Ministral-3-14B-Instruct-2512-BF16", "gemma-4-E4B-it", "gemma-4-E2B-it"]
OUT = os.path.join(ROOT, "outputs", "cross_generator", "en", "human_skip1")


def load(tree, tag):
    p = os.path.join(ROOT, tree, "en", "vectors", tag, "emotion_vectors.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def dirs(payload, emotions):
    L = int(payload["metadata"]["target_layer"])
    v = np.stack([np.asarray(payload["vectors_by_layer"][e], dtype=np.float64)[L] for e in emotions])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = v - v.mean(0)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def agreement(a, b):
    n = len(a)
    C = a @ b.T
    iu = np.triu_indices(n, 1)
    rsa = float(np.corrcoef(rankdata(1 - (a @ a.T)[iu]), rankdata(1 - (b @ b.T)[iu]))[0, 1])
    off = C[~np.eye(n, dtype=bool)]
    return float(np.diag(C).mean()), float(np.percentile(off, 95)), int((C.argmax(1) == np.arange(n)).sum()), rsa


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in ("ed", "ge"):
        for tag in MODELS:
            syn = load("outputs", tag)
            for skip, tree in (("skip0", f"outputs_human_{ds}"), ("skip1", f"outputs_human_{ds}_skip1")):
                hum = load(tree, tag)
                if syn is None or hum is None:
                    continue
                emos = sorted(set(hum["vectors_by_layer"]) & set(syn["vectors_by_layer"]))
                c, null, nn, rsa = agreement(dirs(hum, emos), dirs(syn, emos))
                rows.append({"dataset": ds, "model": tag, "pool": skip, "n_emotions": len(emos),
                             "cos": c, "null95": null, "NN": f"{nn}/{len(emos)}", "RSA": rsa})
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(OUT, "geometry_skip0_vs_skip1.csv"), index=False)
    print("## Geometry: human vs synthetic (gemma-generated) directions\n")
    print(g.round(3).to_string(index=False))
    cols = ["dataset", "model", "center", "chance", "human_to_human", "gemma_to_human", "gpt_to_human",
            "human_to_gemma", "human_to_gpt"]
    parts = []
    for pool, sub, cmd in (("skip1", "human_skip1", "python scripts/15b_human_probe_scan.py --tree_suffix _skip1"),
                           ("skip0", "human", "python scripts/15b_human_probe_scan.py   (first-token-included trees)")):
        path = os.path.join(ROOT, "outputs", "cross_generator", "en", sub, "probe_final_fair.csv")
        if os.path.exists(path):
            parts.append(pd.read_csv(path)[cols].assign(pool=pool))
        else:
            print(f"\n[probes, {pool}] {os.path.relpath(path, ROOT)} not found; it is written by\n    {cmd}")
    if parts:
        m = pd.concat(parts).sort_values(["dataset", "model", "center", "pool"])
        m.to_csv(os.path.join(OUT, "probe_skip0_vs_skip1.csv"), index=False)
        print("\n## Probes (15b, fair layer): macro-F1\n")
        print(m.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
