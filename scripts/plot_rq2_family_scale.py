#!/usr/bin/env python
"""Paper appendix figure `fig:family-scale`: median cross-language macro-F1 (over the 182
train != test pairs) against relative depth, one panel per model family, line style for
scale and colour for direct transfer vs LangCal.

Data are the layerwise probe CSVs (standardized features, 20 classes), read from whichever of
outputs/ or analysis/ holds the 14-language run. Drawn at the printed text width (455 pt),
so font sizes are page points; the legend matches the 10 pt caption in x-height.

    python scripts/plot_rq2_family_scale.py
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
OUT = ROOT / "figures" / "rq2-family-scale"
LANGS = {"en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"}
FAMILIES = [
    ("Ministral 3", [("Ministral-3-8B-Instruct-2512-BF16", "8B", "--"), ("Ministral-3-14B-Instruct-2512-BF16", "14B", "-")]),
    ("Qwen 2.5", [("Qwen2.5-3B-Instruct", "3B", "--"), ("Qwen2.5-7B-Instruct", "7B", "-")]),
    ("Gemma 4", [("gemma-4-E2B-it", "E2B", "--"), ("gemma-4-E4B-it", "E4B", "-")]),
    ("Qwen 3", [("Qwen3-0.6B", "0.6B", ":"), ("Qwen3-1.7B", "1.7B", "-."), ("Qwen3-4B", "4B", "--"),
                ("Qwen3-8B", "8B", "-")]),
]
COL = {"none": "#9a9ea3", "language_mean": "#2b6a9e"}
NAME = {"none": "direct", "language_mean": "LᴀɴɢCᴀʟ"}
F_TITLE, F_AXIS, F_TICK, F_LEGEND = 9.0, 8.5, 7.0, 8.5


def load(tag):
    for root in ("outputs", "analysis"):
        p = ROOT / root / "cross_language" / tag / "probing" / "results_layerwise.csv"
        if p.exists():
            d = pd.read_csv(p)
            if LANGS <= set(d.test_language):
                d = d[(d.feature_norm == "standardize") & (d.n_classes == 20) & (d.train_language != d.test_language)]
                return d.groupby(["center", "relative_depth"]).macro_f1.median().reset_index()
    raise SystemExit(f"no 14-language probing results for {tag}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.9), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.915, bottom=0.40, wspace=0.08)
    for ax, (fam, members) in zip(axes, FAMILIES):
        for tag, scale, ls in members:
            m = load(tag)
            for center in ("none", "language_mean"):
                s = m[m.center == center]
                ax.plot(s.relative_depth, s.macro_f1, color=COL[center], ls=ls, lw=1.3)
            mid = m[(m.relative_depth >= 0.2) & (m.relative_depth <= 0.8)].groupby("center").macro_f1.median()
            print(f"{tag:36s} middle-layer median: direct {mid['none']:.3f}  LangCal {mid['language_mean']:.3f}")
        ax.set_title(fam, fontsize=F_TITLE, loc="left", pad=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0.1, 0.75)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
        ax.set_xlabel("relative depth", fontsize=F_AXIS, labelpad=1.5)
        ax.tick_params(labelsize=F_TICK, length=2, pad=1.5, colors="#6b7076")
        ax.grid(axis="y", color="#e4e5e7", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c9cbce")
        # scale key for this family, under its panel
        ax.legend([Line2D([], [], color="#555", ls=ls, lw=1.2) for *_, ls in members],
                  [sc for _, sc, _ in members], loc="upper center", bbox_to_anchor=(0.5, -0.27),
                  fontsize=F_LEGEND, frameon=False, ncol=2, handlelength=1.8, columnspacing=0.8,
                  handletextpad=0.3, borderaxespad=0, labelspacing=0.2)
    axes[0].set_ylabel("cross-language macro-F1", fontsize=F_AXIS, labelpad=2)
    fig.legend([Line2D([], [], color=COL[c], lw=2) for c in ("none", "language_mean")],
               [NAME[c] for c in ("none", "language_mean")], loc="lower center", ncol=2, frameon=False,
               fontsize=F_LEGEND, bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=2.0)
    fig.savefig(a.out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(a.out.with_suffix(".png"), dpi=250, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {a.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
