#!/usr/bin/env python3
"""A3-A5: steering analyses on existing judge verdicts (no generation, no GPU).

A3  Closed-loop (setpoint controller; internal name AdaCal) consistency.
    a. Gain 1 against gain 2 against LangCal, per model (the gain-1 generations were
       judged too but never reported).
    b. Does Setpoint's loss (or gain) against LangCal track the target language's
       geometry, as Section 6.3 claims?
       Per (model, language): delta = Setpoint cross hit - LangCal cross hit, against
       that language's mean cross-language RSA (20 emotion directions at the target
       layer, Spearman over the 190 pairwise cosine distances, averaged over the other
       13 languages), and against its no-intervention language validity.
    c. The same/cross asymmetry of LangCal and Setpoint, per model.
A4  Second judge. nemotron-3-ultra verdicts exist for part of Qwen3-8B; row-level
    agreement with gpt-oss-120b and the LangCal lift under each judge.
A5  Per-emotion steering: cross hit, no-intervention rate for that emotion, lift, and
    what the judge says instead when it misses.

Languages follow each model's language gate (scripts/steering_tables.py, 0.5).

    python scripts/cpu_followups/a345_steering_analyses.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import steering_tables as T  # noqa: E402
from rejudge_steering import read_jsonl  # noqa: E402

MODELS = ["Ministral-3-14B-Instruct-2512-BF16", "Qwen3-8B", "Qwen2.5-7B-Instruct", "gemma-4-E4B-it"]
EMO4 = ["happy", "loving", "angry", "sad"]
ALL14 = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
OUT = os.path.join(ROOT, "analysis", "cpu_followups", "a345_steering")
rng = np.random.default_rng(0)


def judged(run_dir, name="judged.jsonl"):
    p = os.path.join(run_dir, name)
    return read_jsonl(p) if os.path.exists(p) else None


def hit_matrix(rows, cond, alpha):
    d = defaultdict(dict)
    for r in rows:
        if r["condition"] == cond and float(r["alpha"]) == alpha:
            d[r["prompt_idx"]][r["emotion"]] = float(r.get("j_emotion") == r["emotion"])
    return {k: [v[e] for e in EMO4] for k, v in d.items() if len(v) == 4}


def boot_diff(A, B, nb=2000):
    """A, B: lang -> {prompt: [4]}; paired mean difference with a prompt bootstrap."""
    per = []
    for L in A:
        ks = sorted(set(A[L]) & set(B[L]))
        per.append(np.array([np.subtract(A[L][k], B[L][k]) for k in ks]))
    obs = np.mean([D.mean() for D in per])
    draws = np.mean([D[rng.integers(0, len(D), (nb, len(D)))].mean(axis=(1, 2)) for D in per], axis=0)
    return obs, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def lang_rsa(tag):
    """Mean cross-language RSA per language from the RQ1 emotion vectors."""
    D = {}
    for L in ALL14:
        p = os.path.join(ROOT, "outputs", L, "vectors", tag, "emotion_vectors.pkl")
        if not os.path.exists(p):
            continue
        v = pickle.load(open(p, "rb"))["vectors"]
        emos = sorted(v)
        M = np.stack([v[e] / np.linalg.norm(v[e]) for e in emos])
        D[L] = (1 - M @ M.T)[np.triu_indices(len(emos), 1)]
    out = {}
    for L in D:
        out[L] = float(np.mean([spearmanr(D[L], D[K])[0] for K in D if K != L]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# A3-A5 steering analyses (existing gpt-oss-120b verdicts)", ""]

    # ------------------------------------------------------------------ A3
    md += ["## A3a. Closed loop (setpoint) gain 1 vs gain 2 vs LangCal (cross condition, gated languages)", "",
           "| model | langs | LangCal hit | CL g1 hit | CL g2 hit | LangCal lang_ok | g1 lang_ok | g2 lang_ok | LangCal flu | g1 flu | g2 flu |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    a3b_rows, a3c = [], []
    for tag in MODELS:
        t = T.build(tag, set(), 0.5)
        runs, _ = T.find_runs(os.path.join(ROOT, "analysis", tag))
        langs = t["langs"]
        stats = defaultdict(list)
        H = {k: {} for k in ("lc_c", "lc_s", "sp_c", "sp_s")}
        for L in langs:
            lc = judged(runs["LangCal"][L]); sp = judged(runs["AdaCal"][L])
            for name, rows, a in (("lc", lc, 0.1), ("g1", sp, 1.0), ("g2", sp, 2.0)):
                cr = [r for r in rows if r["condition"] == "cross" and float(r["alpha"]) == a]
                stats[name + "_hit"].append(np.mean([r.get("j_emotion") == r["emotion"] for r in cr]))
                stats[name + "_lok"].append(np.mean([bool(r.get("j_language_ok")) for r in cr if r.get("j_language_ok") is not None]))
                stats[name + "_flu"].append(np.mean([r["j_fluency"] for r in cr if r.get("j_fluency") is not None]))
            H["lc_c"][L] = hit_matrix(lc, "cross", 0.1); H["lc_s"][L] = hit_matrix(lc, "same", 0.1)
            H["sp_c"][L] = hit_matrix(sp, "cross", 2.0); H["sp_s"][L] = hit_matrix(sp, "same", 2.0)
            a3b_rows.append({"model": tag, "lang": L,
                             "delta_setp_minus_langcal": stats["g2_hit"][-1] - stats["lc_hit"][-1],
                             "delta_g1_minus_langcal": stats["g1_hit"][-1] - stats["lc_hit"][-1],
                             "base_lang_ok": t["base_lok"][L]})
        m = {k: np.mean(v) for k, v in stats.items()}
        md.append(f"| {T.PRETTY[tag]} | {len(langs)} | {m['lc_hit']:.3f} | {m['g1_hit']:.3f} | {m['g2_hit']:.3f} | "
                  f"{m['lc_lok']:.2f} | {m['g1_lok']:.2f} | {m['g2_lok']:.2f} | {m['lc_flu']:.2f} | {m['g1_flu']:.2f} | {m['g2_flu']:.2f} |")
        lc_cs = boot_diff(H["lc_c"], H["lc_s"]); sp_sc = boot_diff(H["sp_s"], H["sp_c"])
        a3c.append((tag, lc_cs, sp_sc))
        rsa = lang_rsa(tag)
        for r in a3b_rows:
            if r["model"] == tag:
                r["mean_rsa"] = rsa.get(r["lang"], np.nan)
    df = pd.DataFrame(a3b_rows)
    df.to_csv(os.path.join(OUT, "a3b_setpoint_vs_geometry.csv"), index=False)
    md += ["", "## A3b. Does closed loop minus LangCal track the target language's geometry?", "",
           "Spearman across a model's gated languages (n = languages).", "",
           "| model | n | rho(delta, mean RSA) | p | rho(delta, baseline lang validity) | p | rho(g1 delta, RSA) |",
           "|---|---|---|---|---|---|---|"]
    for tag in MODELS:
        d = df[df.model == tag].dropna()
        r1 = spearmanr(d.delta_setp_minus_langcal, d.mean_rsa); r2 = spearmanr(d.delta_setp_minus_langcal, d.base_lang_ok)
        r3 = spearmanr(d.delta_g1_minus_langcal, d.mean_rsa)
        md.append(f"| {T.PRETTY[tag]} | {len(d)} | {r1[0]:+.2f} | {r1[1]:.3f} | {r2[0]:+.2f} | {r2[1]:.3f} | {r3[0]:+.2f} |")
    # pooled with ranks within model
    d = df.dropna().copy()
    d["rk_delta"] = d.groupby("model").delta_setp_minus_langcal.rank(); d["rk_rsa"] = d.groupby("model").mean_rsa.rank()
    rp = spearmanr(d.rk_delta, d.rk_rsa)
    md += ["", f"Pooled (ranks within model, n = {len(d)}): rho = {rp[0]:+.2f}, p = {rp[1]:.3f}", ""]
    md += ["## A3c. Same/cross asymmetry of LangCal and the closed loop", "",
           "| model | LangCal cross - same | 95% CI | Closed loop same - cross | 95% CI |", "|---|---|---|---|---|"]
    for tag, a, b in a3c:
        md.append(f"| {T.PRETTY[tag]} | {a[0]:+.3f} | [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} | [{b[1]:+.3f}, {b[2]:+.3f}] |")

    # ------------------------------------------------------------------ A4
    md += ["", "## A4. Second judge (nemotron-3-ultra) on Qwen3-8B", ""]
    tag = "Qwen3-8B"; runs, _ = T.find_runs(os.path.join(ROOT, "analysis", tag))
    rows4, agree = [], defaultdict(list)
    for arm in ("LangCal", "AdaCal", "Raw", "Rotated"):
        for L, d in sorted(runs.get(arm, {}).items()):
            nem = judged(d, "judged_nemotron-3-ultra-550b-a55b.jsonl"); gpt = judged(d)
            if not nem or not gpt:
                continue
            G = {(r["prompt_idx"], r.get("emotion"), r["condition"], float(r["alpha"])): r for r in gpt}
            pairs = [(G.get((r["prompt_idx"], r.get("emotion"), r["condition"], float(r["alpha"]))), r) for r in nem]
            pairs = [(g, n) for g, n in pairs if g and g.get("j_emotion") and n.get("j_emotion")]
            if len(pairs) < 0.9 * len(gpt):
                continue                       # only fully re-judged runs
            for g, n in pairs:
                agree["emotion"].append(g["j_emotion"] == n["j_emotion"])
                if n["condition"] != "baseline":
                    agree["hit"].append((g["j_emotion"] == g["emotion"]) == (n["j_emotion"] == n["emotion"]))
                if g.get("j_language_ok") is not None and n.get("j_language_ok") is not None:
                    agree["lang"].append(g["j_language_ok"] == n["j_language_ok"])
            a = 0.1 if arm != "AdaCal" else 2.0

            def lift(rows):
                cr = [r for r in rows if r["condition"] == "cross" and float(r["alpha"]) == a and r.get("j_emotion")]
                bs = [r for r in rows if r["condition"] == "baseline" and r.get("j_emotion")]
                return (np.mean([r["j_emotion"] == r["emotion"] for r in cr])
                        - np.mean([[r["j_emotion"] == e for e in EMO4] for r in bs]))
            rows4.append({"arm": arm, "lang": L, "lift_gptoss": lift(gpt), "lift_nemotron": lift(nem), "n": len(pairs)})
    d4 = pd.DataFrame(rows4)
    d4.to_csv(os.path.join(OUT, "a4_second_judge.csv"), index=False)
    md.append(f"Fully re-judged runs: {len(d4)} ({', '.join(f'{T.DISPLAY[a]}: {n}' for a, n in d4.arm.value_counts().items())}).")
    md.append(f"Row agreement: emotion {np.mean(agree['emotion']):.3f}, hit {np.mean(agree['hit']):.3f}, "
              f"language {np.mean(agree['lang']):.3f} (n = {len(agree['emotion'])}).")
    md += ["", "| arm | langs | mean lift (gpt-oss-120b) | mean lift (nemotron) | Spearman across languages |", "|---|---|---|---|---|"]
    for arm, g in d4.groupby("arm"):
        g = g[g.lang.isin(T.build(tag, set(), 0.5)["langs"])]
        md.append(f"| {T.DISPLAY[arm]} | {len(g)} | {g.lift_gptoss.mean():.3f} | {g.lift_nemotron.mean():.3f} | "
                  f"{spearmanr(g.lift_gptoss, g.lift_nemotron)[0]:+.2f} |")

    # ------------------------------------------------------------------ A5
    md += ["", "## A5. Per-emotion steering (cross condition, gated languages)", "",
           "Cells: hit rate / lift over that emotion's own no-intervention rate.", ""]
    rows5 = []
    for tag in MODELS:
        t = T.build(tag, set(), 0.5); runs, _ = T.find_runs(os.path.join(ROOT, "analysis", tag))
        md += [f"### {T.PRETTY[tag]}", "", "| arm | " + " | ".join(EMO4) + " |", "|---|" + "---|" * len(EMO4)]
        miss = {e: Counter() for e in EMO4}
        for arm, _, _, a in T.ARMS:
            cells = []
            for e in EMO4:
                hits, bases = [], []
                for L in t["langs"]:
                    rows = judged(runs[arm][L])
                    cr = [r for r in rows if r["condition"] == "cross" and float(r["alpha"]) == a and r["emotion"] == e]
                    hits.append(np.mean([r.get("j_emotion") == e for r in cr]))
                    bases.append(np.mean([r.get("j_emotion") == e for r in rows if r["condition"] == "baseline"]))
                    if arm == "LangCal":
                        miss[e].update(r.get("j_emotion") for r in cr if r.get("j_emotion") != e)
                h, b = np.mean(hits), np.mean(bases)
                rows5.append({"model": tag, "arm": arm, "emotion": e, "hit": h, "base": b, "lift": h - b})
                cells.append(f"{h:.2f} / {h - b:+.2f}")
            md.append(f"| {T.DISPLAY[arm]} | " + " | ".join(cells) + " |")
        md.append("")
        md.append("LangCal misses, most common judge labels: " + "; ".join(
            f"{e}: " + ", ".join(f"{k} {v / max(sum(miss[e].values()), 1):.0%}" for k, v in miss[e].most_common(3))
            for e in EMO4))
        md.append("")
    pd.DataFrame(rows5).to_csv(os.path.join(OUT, "a5_per_emotion.csv"), index=False)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
