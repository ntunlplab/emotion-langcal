#!/usr/bin/env python3
"""Appendix table tab:layerwise-rsa: median cross-language RSA over the 91 language pairs at
the target layer, at the layer where it peaks, and over all layers at relative depth >= 0.3,
for the ten reader models. Replaces the former Figure rq1-layerwise-rsa.

The target column uses each language's own target layer, as stored in its vector file and
as every other RQ1 analysis does. Only Qwen-2.5 7B has more than one (layer 23 in en, zh,
ko and 18 elsewhere), and its target depth is printed as both values.

RSA follows scripts/rq1_rerun/20_rq1_figures.py (Spearman over the 190 cosine distances of
the 20 unit emotion vectors, per layer from vectors_by_layer).

    python scripts/rq1_rerun/21_layerwise_rsa_table.py
Writes analysis/rq1_rerun/layerwise_rsa_table.{csv,tex}.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("F", ROOT / "scripts" / "rq1_rerun" / "20_rq1_figures.py")
F = importlib.util.module_from_spec(spec)
sys.argv = sys.argv[:1]
spec.loader.exec_module(F)
PAPER_NAME = {"Ministral 3 14B": "Ministral-3 14B", "Ministral 3 8B": "Ministral-3 8B", "Qwen 2.5 7B": "Qwen-2.5 7B",
              "Qwen 2.5 3B": "Qwen-2.5 3B", "Gemma 4 E4B": "Gemma-4 E4B", "Gemma 4 E2B": "Gemma-4 E2B",
              "Qwen 3 8B": "Qwen-3 8B", "Qwen 3 4B": "Qwen-3 4B", "Qwen 3 1.7B": "Qwen-3 1.7B", "Qwen 3 0.6B": "Qwen-3 0.6B"}
ORDER = ["Ministral-3 14B", "Ministral-3 8B", "Gemma-4 E4B", "Gemma-4 E2B", "Qwen-2.5 7B", "Qwen-2.5 3B",
         "Qwen-3 8B", "Qwen-3 4B", "Qwen-3 1.7B", "Qwen-3 0.6B"]


def main():
    tri = np.triu_indices(len(F.LANGS), 1)
    rows = []
    for tag, name, *_ in F.MODELS:
        pks = {l: F.payload(tag, l) for l in F.LANGS}
        emos = sorted(pks["en"]["vectors"])
        nl = len(pks["en"]["vectors_by_layer"][emos[0]])
        depth = np.arange(nl) / (nl - 1)
        T = {l: int(pks[l]["metadata"]["target_layer"]) for l in F.LANGS}
        t_rsa = np.median(F.rsa_matrix({l: F.unit_at(pks[l], emos, T[l]) for l in F.LANGS})[tri])
        t_depth = "/".join(f"{depth[x]:.2f}".lstrip("0") for x in sorted(set(T.values())))
        med = np.array([np.median(F.rsa_matrix({l: F.unit_at(pks[l], emos, L) for l in F.LANGS})[tri])
                        for L in range(nl)])
        b = int(np.argmax(med))
        rows.append(dict(model=PAPER_NAME[name], target_depth=t_depth, target_rsa=t_rsa, best_depth=depth[b],
                         best_rsa=med[b], deep_median=np.median(med[depth >= 0.3])))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows).set_index("model").loc[ORDER]
    out = ROOT / "analysis" / "rq1_rerun"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "layerwise_rsa_table.csv", float_format="%.4f")
    f = lambda x: f"{x:.2f}".lstrip("0")
    tex = [f"{m} & {r.target_depth} & {f(r.target_rsa)} & {f(r.best_depth)} & {f(r.best_rsa)} & {f(r.deep_median)} \\\\"
           for m, r in df.iterrows()]
    (out / "layerwise_rsa_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex))


if __name__ == "__main__":
    main()
