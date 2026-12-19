#!/usr/bin/env python3
"""RQ1 rerun, step 10: every number the paper reports from the RQ1 emotion vectors.

For each of the ten reader models, at its target layer and over the 14 languages:
  variance   eta^2 of the 280 unit vectors under language and emotion labels, silhouette
             scores (cosine distance), and the emotion share after each language's mean
             is removed (Table tab:variance-decomposition, Section 3.2)
  valence    |r| between the first within-language principal component and binary
             valence, per language (Table tab:within-affect-corr, Section 3.2)
  rsa        raw cross-language RSA (Spearman over the 190 cosine distances), full and
             restricted to the 94 same-valence pairs; per-language mean RSA
  fertility  Spearman between the pairwise FLORES fertility gap and RSA, with Mantel
             p-values from 10k joint permutations of the language labels, all pairs /
             without Yoruba / without Yoruba and Swahili, and the per-language correlation
             (Table tab:fertility-rsa)
  perm       for Ministral-3 14B, the label-permutation test of every language pair under
             the full and the same-valence RSA, Holm-corrected over the 91 pairs (App. B)
Across models: Spearman between the language share and direct retention (Table probe-summary).

--vectors-file selects the payload (default emotion_vectors.pkl, the topic-matched vectors
of scripts/rq1_rerun/02_topic_matched_vectors.py, which the paper reports).

    python scripts/rq1_rerun/10_geometry_tables.py
"""
import argparse
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.emotion_metadata import EMOTION_METADATA  # noqa: E402

LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
MODELS = {"Ministral-3-14B-Instruct-2512-BF16": "Ministral 3 14B", "Ministral-3-8B-Instruct-2512-BF16": "Ministral 3 8B",
          "Qwen2.5-7B-Instruct": "Qwen 2.5 7B", "Qwen2.5-3B-Instruct": "Qwen 2.5 3B", "Qwen3-8B": "Qwen 3 8B",
          "Qwen3-4B": "Qwen 3 4B", "Qwen3-1.7B": "Qwen 3 1.7B", "Qwen3-0.6B": "Qwen 3 0.6B",
          "gemma-4-E4B-it": "Gemma 4 E4B", "gemma-4-E2B-it": "Gemma 4 E2B"}
# direct transfer retention of Table tab:probe-summary (probing does not use the vectors)
RETENTION = {"Ministral-3-14B-Instruct-2512-BF16": .59, "Ministral-3-8B-Instruct-2512-BF16": .61,
             "Qwen2.5-7B-Instruct": .55, "Qwen2.5-3B-Instruct": .49, "Qwen3-8B": .57, "Qwen3-4B": .54,
             "Qwen3-1.7B": .50, "Qwen3-0.6B": .30, "gemma-4-E4B-it": .42, "gemma-4-E2B-it": .41}
N_PERM = 10000


def load(tag, fname):
    vs, emos = {}, None
    for l in LANGS:
        path = ROOT / "outputs" / l / "vectors" / tag / fname
        if not path.exists() and fname == "emotion_vectors.sentence_denoised.pkl":
            path = path.with_name("emotion_vectors.pkl")      # not yet replaced by step 2
        pk = pickle.load(open(path, "rb"))
        want_new = fname == "emotion_vectors.pkl"
        is_new = pk["metadata"].get("baseline") == "topic_matched_neutral_narratives"
        assert want_new == is_new, f"{path}: baseline {pk['metadata'].get('baseline')}"
        emos = emos or sorted(pk["vectors"])
        v = np.stack([np.asarray(pk["vectors"][e], dtype=np.float64) for e in emos])
        vs[l] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return emos, vs


def variance(vs, emos):
    X = np.concatenate([vs[l] for l in LANGS]); ne = len(emos)
    lab_l = np.repeat(np.arange(len(LANGS)), ne); lab_e = np.tile(np.arange(ne), len(LANGS))
    g = X.mean(0); tot = ((X - g) ** 2).sum()
    eta = lambda lab, X, g, tot: sum((lab == k).sum() * ((X[lab == k].mean(0) - g) ** 2).sum() for k in np.unique(lab)) / tot
    C = np.concatenate([vs[l] - vs[l].mean(0) for l in LANGS])
    return {"eta_l": eta(lab_l, X, g, tot), "eta_e": eta(lab_e, X, g, tot),
            "s_l": silhouette_score(X, lab_l, metric="cosine"), "s_e": silhouette_score(X, lab_e, metric="cosine"),
            "eta_e_centered": eta(lab_e, C, C.mean(0), ((C - C.mean(0)) ** 2).sum()),
            "s_e_centered": silhouette_score(C, lab_e, metric="cosine")}


def valence_r(v, emos):
    val = np.array([1.0 if EMOTION_METADATA[e]["valence"] == "positive" else -1.0 for e in emos])
    u, s, _ = np.linalg.svd(v - v.mean(0), full_matrices=False)
    return abs(pearsonr(u[:, 0] * s[0], val).statistic)


def rdm(v):
    iu = np.triu_indices(len(v), 1)
    return (1 - v @ v.T)[iu]


def rsa_matrix(vs, keep=None):
    d = {l: rankdata(rdm(vs[l]) if keep is None else rdm(vs[l])[keep]) for l in LANGS}
    M = np.eye(len(LANGS))
    for i, j in combinations(range(len(LANGS)), 2):
        M[i, j] = M[j, i] = np.corrcoef(d[LANGS[i]], d[LANGS[j]])[0, 1]
    return M


def mantel(gap, M, langs, rng):
    idx = [LANGS.index(l) for l in langs]
    G, R = gap[np.ix_(idx, idx)], M[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), 1)
    rho = spearmanr(G[iu], R[iu])[0]
    null = np.empty(N_PERM)
    for b in range(N_PERM):
        p = rng.permutation(len(idx))
        null[b] = spearmanr(G[np.ix_(p, p)][iu], R[iu])[0]
    return rho, (np.sum(np.abs(null) >= abs(rho)) + 1) / (N_PERM + 1)


def holm(p):
    order = np.argsort(p); out = np.empty(len(p)); m = len(p); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); out[i] = min(1.0, run)
    return out


def perm_tests(vs, emos, keep, rng):
    """Per pair: p of the RSA against permuting one language's emotion labels."""
    iu = np.triu_indices(len(emos), 1)
    sel = np.ones(len(iu[0]), bool) if keep is None else keep
    ps = []
    for a, b in combinations(LANGS, 2):
        ra = rankdata(rdm(vs[a])[sel]); obs = np.corrcoef(ra, rankdata(rdm(vs[b])[sel]))[0, 1]
        D = 1 - vs[b] @ vs[b].T
        null = np.empty(N_PERM)
        for k in range(N_PERM):
            p = rng.permutation(len(emos))
            null[k] = np.corrcoef(ra, rankdata(D[np.ix_(p, p)][iu][sel]))[0, 1]
        ps.append((np.sum(null >= obs) + 1) / (N_PERM + 1))
    return holm(np.array(ps)), [f"{a}-{b}" for a, b in combinations(LANGS, 2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vectors-file", default="emotion_vectors.pkl")
    ap.add_argument("--tag", default="topic_matched")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--skip-perm", action="store_true")
    a = ap.parse_args()
    out = ROOT / "analysis" / "rq1_rerun" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    fert = pd.read_csv(ROOT / "analysis/cross_language/_fertility/fertility_by_reader.csv")
    rng = np.random.default_rng(0)
    var_rows, val_rows, rsa_rows, fert_rows = [], [], [], []
    for tag in a.models:
        emos, vs = load(tag, a.vectors_file)
        val = np.array([EMOTION_METADATA[e]["valence"] for e in emos])
        iu = np.triu_indices(len(emos), 1)
        same = val[iu[0]] == val[iu[1]]
        var_rows.append({"model": tag, **variance(vs, emos)})
        val_rows.append({"model": tag, **{l: valence_r(vs[l], emos) for l in LANGS}})
        M, Ms = rsa_matrix(vs), rsa_matrix(vs, same)
        tri = np.triu_indices(len(LANGS), 1)
        mean_rsa = {l: M[i, [j for j in range(len(LANGS)) if j != i]].mean() for i, l in enumerate(LANGS)}
        no_yo = [k for k in range(len(tri[0])) if "yo" not in (LANGS[tri[0][k]], LANGS[tri[1][k]])]
        rsa_rows.append({"model": tag, "rsa_median_91": np.median(M[tri]), "rsa_median_78_no_yo": np.median(M[tri][no_yo]),
                         "same_valence_median_91": np.median(Ms[tri]), "min_pair": M[tri].min(),
                         **{f"mean_{l}": mean_rsa[l] for l in LANGS}})
        pd.DataFrame(M, index=LANGS, columns=LANGS).to_csv(out / f"rsa_matrix_{tag}.csv")
        pd.DataFrame(Ms, index=LANGS, columns=LANGS).to_csv(out / f"rsa_matrix_same_valence_{tag}.csv")
        f = fert[fert.model_tag == tag].set_index("language").rel_fertility_vs_en.reindex(LANGS).values
        gap = np.abs(f[:, None] - f[None, :])
        r_all = mantel(gap, M, LANGS, rng)
        r_noyo = mantel(gap, M, [l for l in LANGS if l != "yo"], rng)
        r_noyosw = mantel(gap, M, [l for l in LANGS if l not in ("yo", "sw")], rng)
        per_lang = spearmanr(f, [mean_rsa[l] for l in LANGS])
        fert_rows.append({"model": tag, "rho_all": r_all[0], "p_all": r_all[1], "rho_no_yo": r_noyo[0], "p_no_yo": r_noyo[1],
                          "rho_no_yo_sw": r_noyosw[0], "p_no_yo_sw": r_noyosw[1],
                          "rho_per_language": per_lang[0], "p_per_language": per_lang[1]})
        print(f"{tag}: done", flush=True)
        if tag == "Ministral-3-14B-Instruct-2512-BF16" and not a.skip_perm:
            for name, keep in (("full", None), ("same_valence", same)):
                p, pairs = perm_tests(vs, emos, keep, rng)
                pd.DataFrame({"pair": pairs, "p_holm": p}).to_csv(out / f"perm_{name}_{tag}.csv", index=False)
                sig = p < 0.05
                has = lambda l: np.array([l in q.split("-") for q in pairs])
                print(f"  perm {name}: significant {sig.sum()}/91, without yo {sig[~has('yo')].sum()}/78, "
                      f"ps pairs {sig[has('ps')].sum()}/13, yo pairs {sig[has('yo')].sum()}/13", flush=True)
    V = pd.DataFrame(var_rows); V["retention"] = V.model.map(RETENTION)
    V.to_csv(out / "variance.csv", index=False)
    pd.DataFrame(val_rows).to_csv(out / "valence_r.csv", index=False)
    pd.DataFrame(rsa_rows).to_csv(out / "rsa_summary.csv", index=False)
    pd.DataFrame(fert_rows).to_csv(out / "fertility_mantel.csv", index=False)
    print(V.round(3).to_string(index=False))
    if len(V) > 2:
        print("rank correlation language share vs retention:", round(spearmanr(V.eta_l, V.retention)[0], 3))
    VR = pd.DataFrame(val_rows).set_index("model")
    print((VR.median(axis=1)).round(2).to_string())
    print(pd.DataFrame(rsa_rows)[["model", "rsa_median_91", "rsa_median_78_no_yo", "same_valence_median_91", "mean_yo", "mean_ps", "mean_sw"]].round(3).to_string(index=False))
    print(pd.DataFrame(fert_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
