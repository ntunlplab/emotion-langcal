#!/usr/bin/env python3
"""Fig. 8 (App. D.1): cross-generator agreement for Ministral-3 14B in the 14 languages.

(a) agreement between the emotion directions estimated from our (Gemma-4-31B) stimuli and
    from the GPT-OSS-120B stimuli: matched cosine, the 95th percentile of mismatched cosines
    (null), and RSA; the number of nearest-neighbour hits out of 20 is printed above.
(b) cross-language RSA of the 91 language pairs within our stimuli against within the
    GPT-OSS stimuli, with the identity line and Spearman rho.

Reads analysis/cross_generator_14lang/{per_language_with_null,rsa_matrix_gemma,rsa_matrix_gpt}.csv.
    python scripts/plot_cross_generator_langs.py [identity|fit]   # line drawn in (b)
Writes figures/cross-generator-langs.{pdf,png}.
"""
from pathlib import Path

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "analysis" / "cross_generator_14lang" / "per_language_with_null.csv")
# appendix figures: fonts in page points (text width 6.3 in), legends 8.5 pt
TITLE, AXIS, TICK, LEGEND, NOTE = 9.0, 8.5, 7.5, 8.5, 7.0
INK, MUTED, GRID = "#22262a", "#6b7076", "#e4e5e7"
C_OURS, C_GPT, C_COS, C_RSA, C_NULL = "#2b6a9e", "#d9822b", "#3d4247", "#7a4fa3", "#a9adb2"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

x = np.arange(len(df))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 1.95), gridspec_kw=dict(width_ratios=[1.9, 1]))
w = 0.32
a1.hlines(df.null95, x - w, x + w, color=C_NULL, lw=2.2, zorder=2)
a1.scatter(x, df.cos, s=18, color=C_COS, zorder=4)
a1.scatter(x, df.RSA, s=20, marker="D", facecolor="white", edgecolor=C_RSA, lw=1.1, zorder=3)
for xi, nn in zip(x, df.NN):
    a1.text(xi, 1.04, nn.split("/")[0], ha="center", va="bottom", fontsize=NOTE, color=MUTED)
a1.text(-0.9, 1.04, "NN", ha="right", va="bottom", fontsize=NOTE, color=MUTED)
D = ROOT / "analysis" / "cross_generator_14lang"
Mg = pd.read_csv(D / "rsa_matrix_gemma.csv", index_col=0)
Mo = pd.read_csv(D / "rsa_matrix_gpt.csv", index_col=0).loc[Mg.index, Mg.columns]
iu = np.triu_indices(len(Mg), 1)
rg, ro = Mg.values[iu], Mo.values[iu]
rho = spearmanr(rg, ro)[0]
print(f"91 pairs: Spearman rho = {rho:.3f}")
a1.set_title("(a) agreement of directions", fontsize=TITLE, color=INK, pad=13)
a1.set_xticks(x)
a1.set_xticklabels(df.lang, fontsize=TICK)
a1.set_xlim(-0.6, len(df) - 0.4)
a1.set_ylim(0.2, 1.03)
LINE = sys.argv[1] if len(sys.argv) > 1 else "identity"
if LINE == "identity":
    a2.plot([0, 1], [0, 1], color="#9a9ea3", lw=0.9, ls="--", zorder=1)
else:
    k, b0 = np.polyfit(rg, ro, 1)
    a2.plot([0.15, 1], [k * 0.15 + b0, k + b0], color="#9a9ea3", lw=0.9, ls="--", zorder=1)
    print(f"fit: slope {k:.2f}, intercept {b0:.2f}, pearson {np.corrcoef(rg, ro)[0, 1]:.3f}")
a2.scatter(rg, ro, s=11, color=C_OURS, alpha=0.75, lw=0, zorder=3)
a2.text(0.05, 0.95, rf"$\rho={rho:.2f}$", transform=a2.transAxes, ha="left", va="top", fontsize=AXIS, color=INK)
a2.set_title("(b) RSA of language pairs", fontsize=TITLE, color=INK, pad=13)
a2.set_xlabel("our stimuli", fontsize=AXIS, color=INK, labelpad=2)
a2.set_ylabel("GPT-OSS stimuli", fontsize=AXIS, color=INK, labelpad=2)
a2.set_xlim(0.15, 1); a2.set_ylim(0.15, 1)
a2.set_xticks([.2, .4, .6, .8, 1]); a2.set_yticks([.2, .4, .6, .8, 1])
a2.set_xticklabels([".2", ".4", ".6", ".8", "1"]); a2.set_yticklabels([".2", ".4", ".6", ".8", "1"])
for ax in (a1, a2):
    ax.tick_params(colors=MUTED, length=2, labelsize=TICK)
    ax.grid(axis="y" if ax is a1 else "both", color=GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9cbce")
fig.tight_layout(w_pad=2.0, rect=(0, 0.08, 1, 1))
leg = dict(loc="upper center", ncol=3, fontsize=LEGEND, frameon=False, handlelength=1.5, columnspacing=1.2,
           handletextpad=0.5)
a1.legend([Line2D([], [], ls="", marker="o", color=C_COS, ms=4.5),
           Line2D([], [], ls="", marker="D", mfc="white", mec=C_RSA, ms=4.5),
           Line2D([], [], color=C_NULL, lw=2.2)], ["matched cosine", "RSA", "null"],
          bbox_to_anchor=(0.5, -0.2), **leg)
out = ROOT / "figures"
stem = "cross-generator-langs" if LINE == "identity" else "cross-generator-langs-fit"
fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(out / f"{stem}.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
print("wrote", out / f"{stem}.pdf")
