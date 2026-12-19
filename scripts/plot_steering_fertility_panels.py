#!/usr/bin/env python
"""Paper figure `fig:steering-fertility`: the steering dissociation and the fertility
scatter as three equal panels of one two-column figure, set side by side with LaTeX
subfigures (the (a)/(b)/(c) labels and the dashed separator are drawn in main.tex).

  (a) steering-fertility-a  mean cosine between the English and the target-language
                            direction, Raw / Rotated / LangCal, Ministral-3 14B
  (b) steering-fertility-b  causal lift over no intervention (%), same variants
  (c) steering-fertility-c  cross-language RSA against the subword-fertility gap

Inputs are the existing per-language values, so no model or vector is loaded:
  (a, b) figures/steering-dissociation-wide.csv
         (scripts/followup/plot_steering_dissociation.py)
  (c)    analysis/rq1_rerun/topic_matched/rsa_matrix_<model>.csv and
         analysis/cross_language/_fertility/fertility_by_reader.csv
         (same as geometry_analysis/scripts/plot_fertility_rsa.py)

Every panel is saved at the same size with the same axes box (no tight bbox), so the
three axes line up when each is included at the same subfigure width.

    python scripts/plot_steering_fertility_panels.py
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
VARIANTS = ["Raw", "Rotated", "Centered"]
COLORS = {"Raw": "#9a9ea3", "Rotated": "#2b6a9e", "Centered": "#c0392b"}
DISPLAY = {"Raw": "Raw", "Rotated": "Rotated", "Centered": "LᴀɴɢCᴀʟ"}
GROUPS = [("yo", "Yoruba pairs", "#c0392b"), ("ps", "Pashto pairs", "#6a3d9a"),
          ("sw", "Swahili pairs", "#e08214")]
OTHER = ("other pairs", "#2b6a9e")
INK, MUTED = "#22262a", "#6b7076"

W, H = 2.05, 1.62                       # inches, every panel
BOX = dict(left=0.20, right=0.97, bottom=0.21, top=0.97)
FS_TICK, FS_LABEL, FS_VALUE, FS_SMALL = 6.5, 7.5, 7.0, 6.0


def style(ax):
    ax.tick_params(labelsize=FS_TICK, colors=MUTED, length=2, pad=1.5)
    ax.grid(color="#e4e5e7", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9cbce")
        ax.spines[s].set_linewidth(0.7)


def new_panel():
    fig = plt.figure(figsize=(W, H))
    fig.subplots_adjust(**BOX)
    return fig, fig.add_subplot(111)


_POS = {"left": (-5, 0, "right", "center"), "right": (5, 0, "left", "center"),
        "above": (0, 4, "center", "bottom"), "below": (0, -4.5, "center", "top")}


def steering_panel(df, col, ylabel, ylim, yticks, sides, fmt, out):
    fig, ax = new_panel()
    x = np.arange(len(VARIANTS))
    wide = df.pivot(index="lang", columns="variant", values=col)[VARIANTS]
    for _, row in wide.iterrows():
        ax.plot(x, row.values, color="#b9bcc0", lw=0.6, zorder=1)
    mean = wide.mean().values
    ax.plot(x, mean, color=INK, lw=1.4, zorder=2)
    for i, v in enumerate(VARIANTS):
        ax.scatter(x[i], mean[i], s=26, color=COLORS[v], edgecolor="white", linewidth=0.8, zorder=3)
        dx, dy, ha, va = _POS[sides[i]]
        ax.annotate(fmt.format(mean[i]), (x[i], mean[i]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=FS_VALUE, fontweight="bold", color=INK, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[v] for v in VARIANTS], fontsize=FS_TICK)
    ax.set_xlim(-0.75, len(VARIANTS) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, color=INK, labelpad=2)
    style(ax)
    ax.tick_params(axis="x", colors=INK)
    ax.grid(axis="x", visible=False)
    save(fig, out)
    return mean


def fertility_panel(model, rsa_tag, out):
    R = pd.read_csv(ROOT / "analysis" / "rq1_rerun" / rsa_tag / f"rsa_matrix_{model}.csv", index_col=0)
    F = pd.read_csv(ROOT / "analysis" / "cross_language" / "_fertility" / "fertility_by_reader.csv")
    f = F[F.model_tag == model].set_index("language").rel_fertility_vs_en
    pairs = list(itertools.combinations(R.index, 2))
    gap = np.array([abs(f[a] - f[b]) for a, b in pairs])
    rsa = np.array([R.loc[a, b] for a, b in pairs])
    rho = spearmanr(gap, rsa)[0]
    group = np.array([next((i for i, (lang, *_) in enumerate(GROUPS) if lang in pr), -1) for pr in pairs])

    fig, ax = new_panel()
    m = group == -1
    ax.scatter(gap[m], rsa[m], s=11, facecolor="none", edgecolor=OTHER[1], lw=0.6, label=OTHER[0], zorder=3)
    for i in (2, 0, 1):                  # legend order: Swahili, Yoruba, Pashto
        lang, label, col = GROUPS[i]
        m = group == i
        ax.scatter(gap[m], rsa[m], s=11, color=col, edgecolor="white", lw=0.3, label=label, zorder=3)
    k, b = np.polyfit(gap, rsa, 1)
    xs = np.array([0, gap.max()])
    ax.plot(xs, k * xs + b, color=INK, lw=1.1, zorder=2)
    ax.text(0.98, 0.97, rf"$\rho = {rho:.2f}$".replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top", fontsize=FS_VALUE, color=INK)
    ax.set_xlabel(r"fertility gap $|f_a - f_b|$", fontsize=FS_LABEL, color=INK, labelpad=1.5)
    ax.set_ylabel("cross-language RSA", fontsize=FS_LABEL, color=INK, labelpad=2)
    ax.set_ylim(0.1, 1.03)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    style(ax)
    ax.legend(loc="lower left", fontsize=FS_SMALL, frameon=False, handletextpad=0.1,
              borderaxespad=0.1, labelspacing=0.25, borderpad=0.1)
    save(fig, out)
    return rho


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.pdf')}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Ministral-3-14B-Instruct-2512-BF16")
    p.add_argument("--rsa-tag", default="topic_matched")
    p.add_argument("--steering-csv", type=Path, default=FIG / "steering-dissociation-wide.csv")
    p.add_argument("--out-prefix", type=Path, default=FIG / "steering-fertility")
    a = p.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    df = pd.read_csv(a.steering_csv)
    stem = str(a.out_prefix)
    cos = steering_panel(df, "cosine", "cosine to target", (0.5, 1.02),
                         [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ("left", "right", "right"), "{:.2f}",
                         Path(stem + "-a"))
    lift = steering_panel(df.assign(lift=df["lift"] * 100), "lift", "lift (%)", (0, 64),
                          [0, 10, 20, 30, 40, 50, 60], ("above", "below", "left"), "{:+.0f}",
                          Path(stem + "-b"))
    rho = fertility_panel(a.model, a.rsa_tag, Path(stem + "-c"))
    print(f"cosine means {np.round(cos, 3)}, lift means {np.round(lift, 1)}, fertility rho {rho:.3f}")


if __name__ == "__main__":
    main()
