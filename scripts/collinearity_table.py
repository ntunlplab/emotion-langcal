#!/usr/bin/env python3
"""Paper Table 24 (`tab:collinearity`) and the numbers quoted with it (Appendix H.3).

For each language, the 20 train-only steering directions at the target layer are
L2-normalized and averaged; the norm of that average is 1 if the inventory points one way
and 0 if it cancels. "Raw" is the topic-paired inventory, "Centered" the LangCal
(emotion-centered) inventory. Also reports the cosine of the removed mean component
between languages, and the cosine between raw and centered directions once the mean
component is projected out of both.

Needs emotion_vectors.{topic_paired,emotion_centered}.trainonly.pkl from
scripts/run_steer_prep.sh.

    python scripts/collinearity_table.py [--model Ministral-3-14B-Instruct-2512-BF16]
"""
from __future__ import annotations

import argparse
import itertools
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def unit_inventory(tag, lang, method):
    p = ROOT / "outputs" / lang / "vectors" / tag / f"emotion_vectors.{method}.trainonly.pkl"
    v = pickle.load(open(p, "rb"))["vectors"]
    M = np.stack([np.asarray(v[e], dtype=np.float64) for e in sorted(v)])
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Ministral-3-14B-Instruct-2512-BF16")
    ap.add_argument("--languages", nargs="+", default=["en", "zh", "ko", "ja", "de", "fr", "ar"])
    a = ap.parse_args()
    means, agree = {}, []
    print("lang   raw  centered")
    for L in a.languages:
        raw, cen = unit_inventory(a.model, L, "topic_paired"), unit_inventory(a.model, L, "emotion_centered")
        m = raw.mean(0)
        print(f"{L:4s} {np.linalg.norm(m):.3f}  {np.linalg.norm(cen.mean(0)):.3f}")
        means[L] = m / np.linalg.norm(m)
        proj = [X - np.outer(X @ means[L], means[L]) for X in (raw, cen)]
        proj = [X / np.linalg.norm(X, axis=1, keepdims=True) for X in proj]
        agree.append(np.min(np.sum(proj[0] * proj[1], axis=1)))
    cos = [float(means[x] @ means[y]) for x, y in itertools.combinations(a.languages, 2)]
    print(f"cosine of the mean component between languages: {min(cos):.2f} to {max(cos):.2f}")
    print(f"raw vs centered with the mean component projected out, minimum cosine: {min(agree):.3f}")


if __name__ == "__main__":
    main()
