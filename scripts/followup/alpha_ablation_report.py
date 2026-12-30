#!/usr/bin/env python3
"""Ministral-3-14B steering alpha ablation: judge-scored dose response of the Raw
(topic_paired) and LangCal (emotion_centered) English directions, cross condition, over
the 12 gated targets of Table 2. alpha 0.1 comes from the main steering runs,
alpha 0.05 / 0.2 / 0.3 from scripts/followup/run_alpha_ablation.sh.

Scoring follows scripts/steering_tables.py: a steered row is a hit when the judge's
dominant emotion is the injected one (an unparsed verdict is a miss); the baseline is
P(judge says e) averaged over the four emotions; every quantity is averaged within a
language first, then over the 12 languages. Intervals are 95% percentile intervals from
a bootstrap over prompts within each language (the four emotions of one prompt are
resampled together), as in Appendix H.5. Paper Table 3 (Section 5.3,
Appendix I.2).

Also reports two checks: the copied alpha = 0 baseline rows re-judged in bundle 3 against
their original verdicts, and the float16 alpha = 0.1 anchors (zh, fr) against the bf16 runs.

    python scripts/followup/alpha_ablation_report.py
Writes analysis/Ministral-3-14B-Instruct-2512-BF16/alpha_ablation/{summary.csv,per_language.csv,
dose_response.pdf/png,report.txt}.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "analysis" / "Ministral-3-14B-Instruct-2512-BF16"
OUT = RUN / "alpha_ablation"
LANGS = ["zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "ps"]
EMOS = ["happy", "loving", "sad", "angry"]
VALENCE = {"happy": 1, "loving": 1, "sad": -1, "angry": -1}
NEG = {"sad", "angry", "afraid", "anxious", "nervous", "hostile", "exasperated", "desperate", "gloomy",
       "brooding", "guilty", "reflective"}
POS = {"happy", "loving", "blissful", "proud", "hopeful", "grateful", "calm", "enthusiastic"}
ARMS = {"Raw": "tp", "LangCal": "ec"}
ALPHAS = [0.05, 0.1, 0.2, 0.3]
B = 2000
rng = np.random.default_rng(42)


def judged(tag):
    return [json.loads(x) for x in open(RUN / f"steering_generation_{tag}" / "judged.jsonl")]


def run_tag(arm, alpha, lang):
    pre = ARMS[arm]
    return f"{pre}_raw_nr_L27_sem200_{lang}" if alpha == 0.1 else f"{pre}_raw_nr_L27_sem200_alphaabl_{lang}"


def cell(arm, alpha, lang):
    rows = [r for r in judged(run_tag(arm, alpha, lang))
            if r["condition"] == "cross" and abs(float(r["alpha"]) - alpha) < 1e-9]
    assert len(rows) == 400, (arm, alpha, lang, len(rows))
    return rows


def wrong_valence(r):
    j = r.get("j_emotion")
    return (VALENCE[r["emotion"]] > 0 and j in NEG) or (VALENCE[r["emotion"]] < 0 and j in POS)


def by_prompt(rows, f):
    d = defaultdict(list)
    for r in rows:
        d[r["prompt_idx"]].append(f(r))
    return {k: float(np.mean(v)) for k, v in d.items()}


def boot_diff(a_rows_by_lang, b_rows_by_lang, f):
    """Mean over languages of (a - b), bootstrapped over prompts within each language."""
    per = []
    for lang in LANGS:
        pa, pb = by_prompt(a_rows_by_lang[lang], f), by_prompt(b_rows_by_lang[lang], f)
        keys = sorted(set(pa) & set(pb))
        per.append(np.array([pa[k] - pb[k] for k in keys]))
    est = float(np.mean([x.mean() for x in per]))
    bs = np.array([np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in per]) for _ in range(B)])
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hit = lambda r: float(r.get("j_emotion") == r["emotion"])
    # baseline: P(judge says e), averaged over the four emotions, per language
    base = {}
    for lang in LANGS:
        b = [r for r in judged(f"ec_raw_nr_L27_sem200_{lang}") if r["condition"] == "baseline"]
        base[lang] = dict(hit=np.mean([np.mean([r.get("j_emotion") == e for r in b]) for e in EMOS]),
                          lang_ok=np.mean([bool(r.get("j_language_ok")) for r in b]),
                          fluency=np.mean([r["j_fluency"] for r in b if r.get("j_fluency") is not None]))
    cells = {(a, al, l): cell(a, al, l) for a in ARMS for al in ALPHAS for l in LANGS}
    per_lang = []
    for (a, al, l), rows in cells.items():
        per_lang.append(dict(arm=a, alpha=al, lang=l, hit=np.mean([hit(r) for r in rows]),
                             lift=np.mean([hit(r) for r in rows]) - base[l]["hit"],
                             lang_ok=np.mean([bool(r.get("j_language_ok")) for r in rows]),
                             fluency=np.mean([r["j_fluency"] for r in rows if r.get("j_fluency") is not None]),
                             neutral=np.mean([r.get("j_emotion") == "neutral" for r in rows]),
                             wrong_valence=np.mean([wrong_valence(r) for r in rows])))
    pl = pd.DataFrame(per_lang)
    pl.to_csv(OUT / "per_language.csv", index=False, float_format="%.4f")
    summ = pl.groupby(["arm", "alpha"])[["hit", "lift", "lang_ok", "fluency", "neutral", "wrong_valence"]].mean()
    summ.to_csv(OUT / "summary.csv", float_format="%.4f")
    bl = {k: np.mean([base[l][k] for l in LANGS]) for k in ("hit", "lang_ok", "fluency")}

    lines = [f"no intervention: hit {bl['hit']:.3f}  language validity {bl['lang_ok']:.3f}  fluency {bl['fluency']:.2f}",
             "", summ.round(3).to_string(), ""]
    rows_of = lambda a, al: {l: cells[(a, al, l)] for l in LANGS}
    lines.append("LangCal minus Raw at the same alpha (cross hit rate):")
    for al in ALPHAS:
        e, lo, hi = boot_diff(rows_of("LangCal", al), rows_of("Raw", al), hit)
        lines.append(f"  alpha {al:<4}: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines.append("Raw at a larger alpha minus LangCal at alpha 0.1 (cross hit rate):")
    for al in (0.2, 0.3):
        e, lo, hi = boot_diff(rows_of("Raw", al), rows_of("LangCal", 0.1), hit)
        lines.append(f"  Raw {al} - LangCal 0.1: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # check 1: the copied baseline rows, re-judged in bundle 3, against their original verdicts
    agree_hit, agree_emo, n = [], [], 0
    for lang in LANGS:
        for pre in ("ec", "tp"):
            old = {r["prompt_idx"]: r for r in judged(f"{pre}_raw_nr_L27_sem200_{lang}") if r["condition"] == "baseline"}
            new = {r["prompt_idx"]: r for r in judged(f"{pre}_raw_nr_L27_sem200_alphaabl_{lang}") if r["condition"] == "baseline"}
            for k in set(old) & set(new):
                agree_emo.append(old[k].get("j_emotion") == new[k].get("j_emotion"))
                agree_hit.append(np.mean([(old[k].get("j_emotion") == e) == (new[k].get("j_emotion") == e) for e in EMOS]))
                n += 1
    lines += ["", f"re-judged baseline rows (identical texts, {n} rows): emotion agreement {np.mean(agree_emo):.3f}, "
                  f"hit agreement {np.mean(agree_hit):.3f}"]
    # check 2: float16 anchors at alpha 0.1 against the bf16 runs
    for a in ARMS:
        for lang in ("zh", "fr"):
            o = cells[(a, 0.1, lang)]
            f16 = [r for r in judged(f"{ARMS[a]}_raw_nr_L27_sem200_a010fp16_{lang}") if r["condition"] == "cross"]
            lines.append(f"dtype anchor {a:7s} {lang}: bf16 hit {np.mean([hit(r) for r in o]):.3f}  "
                         f"fp16 hit {np.mean([hit(r) for r in f16]):.3f}")
    rep = "\n".join(lines)
    (OUT / "report.txt").write_text(rep + "\n")
    print(rep)

    # dose-response figure (not printed in the paper; Table 3 carries the numbers): drawn at
    # the printed text width, fonts in page points
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    col = {"Raw": "#9a9ea3", "LangCal": "#2b6a9e"}
    name = {"Raw": "Raw", "LangCal": "L\u1d00\u0274\u0262C\u1d00\u029f"}
    panels = (("hit", "cross hit rate", bl["hit"]), ("lang_ok", "language validity", bl["lang_ok"]),
              ("fluency", "fluency (1 to 5)", bl["fluency"]))
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.15))
    for ax, (k, yl, b0) in zip(axes, panels):
        for a in ARMS:
            y = [summ.loc[(a, al), k] for al in ALPHAS]
            xs = ([0] if b0 is not None else []) + ALPHAS
            ys = ([b0] if b0 is not None else []) + y
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.6, color=col[a], label=name[a])
        ax.axvline(0.1, color="#c9cbce", lw=0.8, ls=":", zorder=0)
        ax.set_xticks([0] + ALPHAS)
        ax.set_xticklabels(["0", ".05", ".1", ".2", ".3"])
        ax.set_xlim(-0.015, 0.315)
        ax.set_xlabel(r"$\alpha$", fontsize=8.5, labelpad=1)
        ax.set_title(yl, fontsize=8.5, pad=3)
        ax.tick_params(labelsize=7, length=2, pad=1.5, colors="#6b7076")
        ax.grid(color="#e4e5e7", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c9cbce")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=2.0, handlelength=2.2)
    for d, stem in ((OUT, "dose_response"), (ROOT / "figures", "steering-alpha-ablation")):
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(d / f"{stem}.png", dpi=250, bbox_inches="tight", pad_inches=0.02)

if __name__ == "__main__":
    main()
