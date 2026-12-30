#!/usr/bin/env python3
"""Cross-generator replication of the cross-language geometry for Ministral-3 14B on all
14 languages (App. D.1; Fig. 8 is drawn from its output by plot_cross_generator_langs.py).

Estimators, on all 14 languages:
  per language   cos / null95 / NN / RSA between the Gemma-tree and GPT-tree directions
                 (mean direction removed, target layer); null95 is the 95th percentile
                 of the mismatched-emotion cosines
  per tree       14x14 cross-language RSA matrix on the raw unit directions
  agreement      Spearman rho between the two matrices over the 91 pairs, with a 95%
                 interval from resampling the 20 emotions
  per language   mean RSA to the other 13 languages inside each tree

    python scripts/cross_generator_14lang.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "cross_generator_14lang"
TAG = "Ministral-3-14B-Instruct-2512-BF16"
LANGS = ["en", "de", "nl", "fr", "es", "it", "pt", "zh", "ja", "ko", "ar", "sw", "yo", "ps"]
EMOTIONS = yaml.safe_load(open(ROOT / "config" / "emotions.yaml"))["core_20"]
N_BOOT = 2000


def load(root, lang):
    with open(ROOT / root / lang / "vectors" / TAG / "emotion_vectors.pkl", "rb") as f:
        return pickle.load(f)


def raw_dirs(payload, emotions):
    """Unit emotion directions at the payload's own target layer (RQ1 convention)."""
    L = int(payload["metadata"]["target_layer"])
    v = np.stack([np.asarray(payload["vectors_by_layer"][e], dtype=np.float64)[L] for e in emotions])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def mean_removed(v):
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = v - v.mean(axis=0)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def agreement(a, b):
    n = a.shape[0]
    C = a @ b.T
    iu = np.triu_indices(n, k=1)
    rsa = float(np.corrcoef(rankdata(1 - (a @ a.T)[iu]), rankdata(1 - (b @ b.T)[iu]))[0, 1])
    null95 = float(np.percentile(C[~np.eye(n, dtype=bool)], 95))
    return float(np.diag(C).mean()), null95, rsa, int((C.argmax(axis=1) == np.arange(n)).sum())


def lang_rsa_matrix(dirs, langs):
    d = {}
    for lg in langs:
        x = dirs[lg]
        iu = np.triu_indices(x.shape[0], k=1)
        d[lg] = rankdata((1.0 - x @ x.T)[iu])
    M = np.eye(len(langs))
    for i, a in enumerate(langs):
        for j in range(i + 1, len(langs)):
            M[i, j] = M[j, i] = float(np.corrcoef(d[a], d[langs[j]])[0, 1])
    return M


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    gem, gpt, rows = {}, {}, []
    for lang in LANGS:
        A, B = load("outputs", lang), load("outputs_gpt", lang)
        emos = [e for e in EMOTIONS if e in A["vectors_by_layer"] and e in B["vectors_by_layer"]]
        gem[lang], gpt[lang] = raw_dirs(A, emos), raw_dirs(B, emos)
        cos, null95, rsa, nn = agreement(mean_removed(gem[lang]), mean_removed(gpt[lang]))
        rows.append({"lang": lang, "cos": cos, "null95": null95, "NN": f"{nn}/{len(emos)}", "RSA": rsa})
    langs = list(LANGS)
    Mg, Mp = lang_rsa_matrix(gem, langs), lang_rsa_matrix(gpt, langs)
    iu = np.triu_indices(len(langs), k=1)
    rho = spearmanr(Mg[iu], Mp[iu])[0]
    n = gem[langs[0]].shape[0]
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        g = lang_rsa_matrix({l: gem[l][idx] for l in langs}, langs)
        q = lang_rsa_matrix({l: gpt[l][idx] for l in langs}, langs)
        draws.append(spearmanr(g[iu], q[iu])[0])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    for i, r in enumerate(rows):
        o = [j for j in range(len(langs)) if j != i]
        r["meanRSA_gemma"], r["meanRSA_gpt"] = Mg[i, o].mean(), Mp[i, o].mean()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_language_with_null.csv", index=False)
    pd.DataFrame(Mg, index=langs, columns=langs).to_csv(OUT / "rsa_matrix_gemma.csv")
    pd.DataFrame(Mp, index=langs, columns=langs).to_csv(OUT / "rsa_matrix_gpt.csv")
    summary = (f"{len(langs)} languages, {len(iu[0])} pairs: Spearman rho = {rho:.3f}, "
               f"95% CI [{lo:.3f}, {hi:.3f}] ({N_BOOT} emotion resamples); "
               f"RSA higher in the GPT-OSS tree for {int((Mp[iu] > Mg[iu]).sum())} of {len(iu[0])} pairs")
    (OUT / "summary.txt").write_text(summary + "\n")
    print(summary)
    print(df.round(3).to_string(index=False))
    for name, M in (("gemma", Mg), ("gpt", Mp)):
        m = df.set_index("lang")[f"meanRSA_{name}"]
        print(name, "lowest:", m.sort_values().index[:3].tolist())


if __name__ == "__main__":
    main()
