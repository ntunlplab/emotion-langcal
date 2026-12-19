#!/usr/bin/env python
"""Paper figure `rq2-confusion`: pooled cross-language confusion of the emotion probes,
direct (raw) against LangCal, for one reader model.

Reproduces the published panels for Ministral-3 14B (correct 52% / 62%,
e.g. exasperated->angry 29 / 30): confusion counts summed over all 182 cross-language
(train != test) pairs of the 14 languages and over the layers at relative depth 0.2-0.8,
standardized features, row-normalized to percent of the true-label row. The diagonal is
masked and its mean, the share of correct predictions, reported in the panel title.

    python geometry_analysis/scripts/plot_rq2_confusion.py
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
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
ORDER = ("happy blissful enthusiastic hopeful proud grateful loving calm reflective brooding "
         "gloomy sad guilty desperate afraid anxious nervous exasperated angry hostile").split()
# near-synonym groups: (name, first index, last index, colour)
GROUPS = [("joy", 0, 3, "#c0392b"), ("sadness", 8, 11, "#7b2cbf"),
          ("fear", 14, 16, "#009e73"), ("anger", 17, 19, "#111111")]
INK, MUTED = "#22262a", "#6b7076"


def pooled(tag: str, center: str, cache: Path) -> np.ndarray:
    if cache.exists():
        return pd.read_csv(cache, index_col=0).loc[ORDER, ORDER].values
    root = ROOT / "outputs" / "cross_language" / tag / "probing"
    res = pd.read_csv(root / "results_layerwise.csv", usecols=["layer", "relative_depth"]).drop_duplicates()
    layers = sorted(res[(res.relative_depth >= 0.2) & (res.relative_depth <= 0.8)].layer.unique())
    M = np.zeros((20, 20))
    for s, t in itertools.product(LANGS, LANGS):
        if s == t:
            continue
        for L in layers:
            d = pd.read_csv(root / "confusion_matrices" /
                            f"train-{s}_test-{t}_layer-{L}_norm-standardize_center-{center}.csv", index_col=0)
            M += d.loc[ORDER, ORDER].values
    P = M / M.sum(1, keepdims=True) * 100
    pd.DataFrame(P, index=ORDER, columns=ORDER).to_csv(cache, float_format="%.4f")
    return P


def panel(ax, P, title, vmax, cmap):
    Q = P.copy()
    np.fill_diagonal(Q, np.nan)
    ax.imshow(Q, cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    for i in range(20):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, color="#d9dadc", lw=0))
        for j in range(20):
            if i != j and P[i, j] >= 10:
                ax.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center", fontsize=5.2,
                        color="white" if P[i, j] >= 0.6 * vmax else INK)
    for name, a, b, col in GROUPS:
        ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a + 1, b - a + 1, fill=False, ec=col, lw=1.9))
    labels = list(ORDER)
    ax.set_xticks(range(20))
    ax.set_yticks(range(20))
    ax.set_xticklabels(labels, rotation=90, fontsize=5.6)
    ax.set_yticklabels(labels, fontsize=5.6)
    for tl in (ax.get_xticklabels(), ax.get_yticklabels()):
        for k, lab in enumerate(tl):
            col = next((c for _, a, b, c in GROUPS if a <= k <= b), MUTED)
            lab.set_color(col)
            if col != MUTED:
                lab.set_fontweight("bold")
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7.5, color=INK, pad=3)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Ministral-3-14B-Instruct-2512-BF16")
    p.add_argument("--out", type=Path, default=ROOT / "figures" / "rq2-confusion")
    p.add_argument("--figsize", type=float, nargs=2, default=(5.83, 1.9))
    a = p.parse_args()

    cache_dir = ROOT / "geometry_analysis" / "figures" / "confusion"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = pooled(a.model, "none", cache_dir / f"rq2-confusion-cross_raw-{a.model}.csv")
    cen = pooled(a.model, "language_mean", cache_dir / f"rq2-confusion-cross_centered-{a.model}.csv")
    print(f"correct: raw {np.diag(raw).mean():.1f}%, LangCal {np.diag(cen).mean():.1f}%")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#d9dadc")
    vmax = 30
    fig = plt.figure(figsize=a.figsize)
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.035), wspace=0.12)
    a1, a2, cax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    sc = "LᴀɴɢCᴀʟ"
    panel(a1, raw, f"(a) Raw, correct {np.diag(raw).mean():.0f}%", vmax, cmap)
    panel(a2, cen, f"(b) {sc}, correct {np.diag(cen).mean():.0f}%", vmax, cmap)
    a2.set_yticklabels([])
    a1.set_ylabel("true emotion", fontsize=6.5, color=INK, labelpad=1)
    for ax in (a1, a2):
        ax.set_xlabel("predicted emotion", fontsize=6.5, color=INK, labelpad=1)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cmap), cax=cax, extend="max")
    cb.ax.tick_params(labelsize=5.6, length=2, colors=MUTED)
    cb.set_label("% of true-label row", fontsize=6, color=INK, labelpad=2)
    cb.outline.set_visible(False)
    # near-synonym groups as a one-row legend centred under the whole figure, in the group colours
    handles = [Line2D([], [], ls="", marker="")] + [
        Line2D([], [], marker="s", ls="", ms=6, mfc="none", mec=c, mew=1.9) for *_, c in GROUPS]
    # full emotion names make the x tick labels tall, so anchor the legend under the x-axis labels
    fig.canvas.draw()
    bottom = min(ax.xaxis.label.get_window_extent().y0 for ax in (a1, a2))
    y0 = fig.transFigure.inverted().transform((0, bottom))[1] - 0.005
    leg = fig.legend(handles, ["near-synonym groups"] + [g[0] for g in GROUPS], loc="upper center",
                     bbox_to_anchor=(0.5, y0), ncol=len(GROUPS) + 1, frameon=False, fontsize=6.3,
                     handletextpad=0.5, columnspacing=1.4, handlelength=1.0)
    for t, col in zip(leg.get_texts(), [INK] + [g[3] for g in GROUPS]):
        t.set_color(col)
        if col != INK:
            t.set_fontweight("bold")
    fig.savefig(a.out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(a.out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {a.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
