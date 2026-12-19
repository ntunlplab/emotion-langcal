#!/usr/bin/env python
"""Paper figure `fig:layerwise-transfer`: layerwise cross-lingual probe transfer in
Ministral-3 14B, direct (top) and LangCal (bottom), training on English, Chinese, and
Swahili (columns), one line per test language.

Drawn at the printed
size of the paper (full text width, 455 pt), so the font sizes below are page points.

    python scripts/plot_layerwise_transfer_enzhsw.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "cross_language" / "Ministral-3-14B-Instruct-2512-BF16" / "probing" / "results_layerwise.csv"
OUT = ROOT / "figures" / "layerwise-transfer-enzhsw"
TRAIN = ("en", "zh", "sw")
ROWS = (("none", "Direct"), ("language_mean", "LᴀɴɢCᴀʟ"))
ORDER = ("nl", "en", "de", "fr", "it", "pt", "es", "ps", "zh", "ja", "ko", "ar", "sw", "yo")
NAMES = {"en": "English", "zh": "Chinese", "ko": "Korean", "ja": "Japanese", "fr": "French", "de": "German",
         "pt": "Portuguese", "es": "Spanish", "ar": "Arabic", "it": "Italian", "nl": "Dutch", "sw": "Swahili",
         "yo": "Yoruba", "ps": "Pashto"}
COLORS = {"nl": "#08306b", "en": "#08519c", "fr": "#2171b5", "de": "#4292c6", "it": "#6baed6", "pt": "#9ecae1",
          "es": "#c6dbef", "zh": "#a50f15", "ja": "#cb181d", "ko": "#fb6a4a", "ar": "#006d2c", "sw": "#31a354",
          "yo": "#a1d99b", "ps": "#6a51a3"}
F_TITLE, F_AXIS, F_TICK, F_LEGEND = 7.5, 7.0, 6.0, 6.5


def build(df):
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 2.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.935, bottom=0.235, wspace=0.07, hspace=0.12)
    for r, (center, row_label) in enumerate(ROWS):
        for c, train in enumerate(TRAIN):
            ax = axes[r, c]
            sub = df[(df.center == center) & (df.train_language == train)]
            for test in ORDER:
                line = sub[sub.test_language == test].sort_values("relative_depth")
                ax.plot(line.relative_depth, line.macro_f1, color=COLORS[test], marker="o", markersize=1.6,
                        linewidth=0.9, alpha=0.95, zorder=3 if test == train else 2)
            ax.axhline(0.05, color="#6b6b6b", ls="--", lw=1.0, zorder=1)
            ax.set_ylim(0, 1)
            ax.set_xlim(-0.03, 1.03)
            ax.grid(color="#e6e6e6", lw=0.5)
            ax.tick_params(labelsize=F_TICK, length=2, pad=1.5)
            if r == 0:
                ax.set_title(f"train = {NAMES[train]}", fontsize=F_TITLE, pad=2.5)
            if r == 1:
                ax.set_xlabel("relative depth", fontsize=F_AXIS, labelpad=1.5)
            if c == 0:
                ax.set_ylabel("macro-F1", fontsize=F_AXIS, labelpad=2)
        box = axes[r, 0].get_position()
        fig.text(0.008, box.y0 + box.height / 2, row_label, rotation=90, ha="left", va="center",
                 fontsize=F_TITLE, fontweight="bold")
    handles = [Line2D([], [], color=COLORS[l], marker="o", markersize=2.5, lw=1.0) for l in ORDER]
    handles.append(Line2D([], [], color="#6b6b6b", ls="--", lw=1.0))
    fig.legend(handles, [NAMES[l] for l in ORDER] + ["chance"], loc="lower center", ncol=8, frameon=False,
               fontsize=F_LEGEND, bbox_to_anchor=(0.54, 0.0), handlelength=1.6, handletextpad=0.3,
               columnspacing=0.9, labelspacing=0.3, borderaxespad=0.1)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    df = pd.read_csv(a.source)
    df = df[(df.n_classes == 20) & (df.feature_norm == "standardize")]
    assert set(ORDER) <= set(df.test_language), f"missing test languages in {a.source}"
    fig = build(df)
    fig.savefig(a.out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(a.out.with_suffix(".png"), dpi=250, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {a.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
