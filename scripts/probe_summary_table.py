"""Paper Table 1 (`tab:probe-summary`): cross-lingual probing, direct vs LangCal.

Per (center, train, test) pair take the median macro-F1 over relative depth 0.2-0.8
(standardize, valid split), then the median over the 14 within-language (diagonal) and
182 cross-language pairs. Retention = cross / within; gap closure =
(R_LangCal - R_direct) / (1 - R_direct). Also counts the cross-language pairs that
LangCal improves.

  python scripts/probe_summary_table.py                     # the ten paper models
  python scripts/probe_summary_table.py outputs:Qwen3-8B    # <root>:<model_tag> ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MODELS = ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B",
          "Qwen3-8B", "Ministral-3-8B-Instruct-2512-BF16", "Ministral-3-14B-Instruct-2512-BF16",
          "gemma-4-E2B-it", "gemma-4-E4B-it"]


def load(root, tag):
    df = pd.read_csv(REPO / root / "cross_language" / tag / "probing" / "results_layerwise.csv")
    return df[(df.feature_norm == "standardize") & (df.test_split == "valid")]


def summary(df, langs=None):
    mid = df[(df.relative_depth >= 0.2) & (df.relative_depth <= 0.8)]
    pairs = mid.groupby(["center", "train_language", "test_language"])["macro_f1"].median().reset_index()
    out = {}
    for c in ("none", "language_mean"):
        piv = pairs[pairs.center == c].pivot(index="train_language", columns="test_language", values="macro_f1")
        L = [l for l in (langs or list(piv.index)) if l in piv.index]
        M = piv.loc[L, L].to_numpy()
        off = ~np.eye(len(L), dtype=bool)
        out[c] = {"within": float(np.median(np.diag(M))), "cross": float(np.median(M[off])), "langs": L,
                  "per_lang_within": dict(zip(L, np.diag(M).round(3).tolist())),
                  "per_lang_cross_as_test": dict(zip(L, [float(np.median(np.delete(M[:, j], j))) for j in range(len(L))])),
                  "per_lang_cross_as_train": dict(zip(L, [float(np.median(np.delete(M[i], i))) for i in range(len(L))]))}
    r = {"within": out["none"]["within"], "cross_direct": out["none"]["cross"], "cross_langcal": out["language_mean"]["cross"]}
    r["ret_direct"] = r["cross_direct"] / r["within"]
    r["ret_langcal"] = r["cross_langcal"] / out["language_mean"]["within"]
    r["gap_closure"] = (r["ret_langcal"] - r["ret_direct"]) / (1 - r["ret_direct"])
    p = pairs[pairs.train_language != pairs.test_language].pivot_table(
        index=["train_language", "test_language"], columns="center", values="macro_f1")
    r["n_improved"], r["n_cross"] = int((p["language_mean"] > p["none"]).sum()), len(p)
    r["detail"] = out
    # layerwise: mean over within pairs and over cross pairs, per relative depth
    lw = []
    for (c, d), g in df.groupby(["center", "relative_depth"]):
        same = g[g.train_language == g.test_language]["macro_f1"]
        cross = g[g.train_language != g.test_language]["macro_f1"]
        lw.append({"center": c, "rel_depth": float(d), "within": float(same.mean()), "cross": float(cross.mean())})
    r["layerwise"] = lw
    return r


if __name__ == "__main__":
    for spec in sys.argv[1:] or [f"outputs:{m}" for m in MODELS]:
        root, tag = spec.split(":")
        r = summary(load(root, tag))
        print(f"{tag:40s} within {r['within']:.3f}  direct {r['cross_direct']:.3f}  LangCal {r['cross_langcal']:.3f}  "
              f"ret {r['ret_direct']:.0%} -> {r['ret_langcal']:.0%}  gap closed {r['gap_closure']:.0%}  "
              f"improved {r['n_improved']}/{r['n_cross']}  langs={len(r['detail']['none']['langs'])}")
