#!/usr/bin/env python
# CODE REVIEW: PENDING
"""Paper figure `steering-dissociation`: geometric alignment vs causal effect.

Recomputes everything from the steering artifacts.

Three direction variants on Ministral-3-14B (en -> T, T in the twelve steering
targets of the main table):

  Raw      — topic_paired en vector                (run tp_raw_nr_L27_sem200)
  Rotated  — topic_paired, procrustes_span to T    (run tp_proc20_nr_L27_sem200)
  Centered — emotion_centered en vector            (run ec_raw_nr_L27_sem200)

(a) cosine(v_e^en [rotated], v_e^T) at the L27 trainonly vectors, averaged over
    the four steered emotions. By default (the paper's figure, mean 0.97) "Rotated"
    uses the leave-one-emotion-out map fitted on the 20-emotion pool. The steered
    Rotated arm (tp_proc20, --align_fit all) fits the map with the steered emotion
    included; --rotation_fit all plots the cosine of that injected direction instead
    (mean 0.99 for Ministral-3 14B).
(b) lift = cross hit rate − baseline P(judge says e), baseline averaged over the
    four emotions, from judged.jsonl.

Writes <out>.pdf/.png and <out>.csv (per-language values).

Usage:
    python scripts/followup/plot_steering_dissociation.py
    python scripts/followup/plot_steering_dissociation.py --figsize 6.8 1.6 --out /tmp/x
    # the paper's single-column wide version (fig:steering-dissociation)
    python scripts/followup/plot_steering_dissociation.py --out figures/steering-dissociation-wide \\
        --figsize 3.37 1.5 --font_scale 1.5 --legend --lift_percent
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.analysis_utils import load_vectors
from src.steering_causal import aligned_source_vectors

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
RUN_DIR = ROOT / "analysis" / "Ministral-3-14B-Instruct-2512-BF16"
# The twelve steering targets of the paper's Table tab-steering-results (Ministral's gated
# set: yo is excluded, its no-intervention generations are never in Yoruba). The figure
# originally used six languages, a leftover from when only those had vectors; with all
# twelve its lift means match the table's Delta column.
LANGS = ["zh", "ko", "ja", "ar", "de", "fr", "it", "es", "pt", "nl", "sw", "ps"]
EMOTIONS = ["happy", "loving", "sad", "angry"]
VARIANTS = ["Raw", "Rotated", "Centered"]
RUN_TAGS = {
    "Raw": "tp_raw_nr_L27_sem200",
    "Rotated": "tp_proc20_nr_L27_sem200",
    "Centered": "ec_raw_nr_L27_sem200",
}
COLORS = {"Raw": "#9a9ea3", "Rotated": "#2b6a9e", "Centered": "#c0392b"}
# Tick labels as the paper names the arms. "Centered" is the paper's \textsc{LangCal};
# DejaVu Sans has the Unicode small capitals, so this renders as small caps without usetex.
DISPLAY = {"Raw": "Raw", "Rotated": "Rotated", "Centered": "L\u1d00\u0274\u0262C\u1d00\u029f"}
INK, MUTED = "#22262a", "#6b7076"


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def alignment_cosines(lang: str, loo: bool = True) -> dict:
    out = {}
    for method in ("topic_paired", "emotion_centered"):
        _, src, _, _ = load_vectors(MODEL_ID, "en", method, "trainonly")
        _, tgt, _, _ = load_vectors(MODEL_ID, lang, method, "trainonly")
        raw = np.mean([_cos(src[e], tgt[e]) for e in EMOTIONS])
        if method == "topic_paired":
            pool = [e for e in src if e in tgt]
            rot = aligned_source_vectors(src, tgt, EMOTIONS, method="procrustes_span",
                                         fit_emotions=pool, loo=loo)
            out["Raw"] = raw
            out["Rotated"] = np.mean([_cos(rot[e], tgt[e]) for e in EMOTIONS])
        else:
            out["Centered"] = raw
    return out


def causal_lift(tag: str, lang: str) -> float:
    path = RUN_DIR / f"steering_generation_{tag}_{lang}" / "judged.jsonl"
    rows = [json.loads(line) for line in path.open()]
    base = [r for r in rows if r["condition"] == "baseline" and r["j_emotion"] is not None]
    cross = [r for r in rows if r["condition"] == "cross" and r["j_emotion"] is not None]
    p_base = np.mean([np.mean([r["j_emotion"] == e for r in base]) for e in EMOTIONS])
    hit = np.mean([r["j_emotion"] == r["emotion"] for r in cross])
    return float(hit - p_base)


def collect(loo: bool = True) -> pd.DataFrame:
    recs = []
    for lang in LANGS:
        cos = alignment_cosines(lang, loo=loo)
        for v in VARIANTS:
            recs.append({"lang": lang, "variant": v, "cosine": cos[v],
                         "lift": causal_lift(RUN_TAGS[v], lang)})
    return pd.DataFrame(recs)


# where each mean-value label sits relative to its point: (dx, dy, ha, va) in points
_LABEL_POS = {"left": (-5, 0, "right", "center"), "right": (5, 0, "left", "center"),
              "above": (0, 4.5, "center", "bottom"), "below": (0, -5, "center", "top"),
              "upper right": (5, 1, "left", "bottom")}


def _panel(ax, df, col, title, ylabel, ylim, yticks, label_side, fs=1.0, fmt="{:.2f}",
           xlabels=True, title_fs=None, label_every=1, label_from=0, x_left=-0.6):
    x = np.arange(len(VARIANTS))
    wide = df.pivot(index="lang", columns="variant", values=col)[VARIANTS]
    for _, row in wide.iterrows():
        ax.plot(x, row.values, color="#b9bcc0", lw=0.7, zorder=1)
    mean = wide.mean().values
    ax.plot(x, mean, color=INK, lw=1.5, zorder=2)
    for i, v in enumerate(VARIANTS):
        ax.scatter(x[i], mean[i], s=24 * fs, color=COLORS[v], edgecolor="white",
                   linewidth=0.8, zorder=3)
        dx, dy, ha, va = _LABEL_POS[label_side[i]]
        ax.annotate(fmt.format(mean[i]), (x[i], mean[i]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=6.8 * fs,
                    fontweight="bold", color=INK, zorder=4)
    ax.set_title(title, fontsize=title_fs or 8 * fs, color=INK, pad=3)
    ax.set_ylabel(ylabel, fontsize=7 * fs, color=INK, labelpad=2)
    ax.set_xticks(x)
    if xlabels:
        ax.set_xticklabels([DISPLAY[v] for v in VARIANTS], fontsize=6.3 * fs, color=INK)
    else:
        ax.set_xticklabels([])
    ax.set_xlim(x_left, len(VARIANTS) - 0.72)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    # a flat panel keeps a gridline at every tick but labels only every other one
    tf = "{:.0f}" if all(float(t).is_integer() for t in yticks) else "{:.1f}"
    ax.set_yticklabels([tf.format(t) if (i - label_from) % label_every == 0 else ""
                        for i, t in enumerate(yticks)])
    ax.tick_params(axis="y", labelsize=6.5 * fs, colors=MUTED, length=2, pad=1.5)
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.grid(axis="y", color="#e4e5e7", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9cbce")
        ax.spines[s].set_linewidth(0.7)


def plot(df: pd.DataFrame, out: Path, figsize, fs=1.0, legend=False, lift_percent=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    # At fs > 1 the two one-line titles do not fit a single column at 8*fs pt (246 pt of
    # text in 243 pt), so they are set at the axis-label size and panel (a), whose title
    # is longer, gets more width.
    big = fs > 1.0
    tfs = 7 * fs if big else None
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize,
                               gridspec_kw={"width_ratios": (1.2, 1) if big else (1, 1)})
    # The long axis labels do not fit beside a short (wide-format) panel.
    short = figsize[1] < 2.0 or big
    flat = big and figsize[1] < 1.7
    le = 2 if flat else 1
    ta = "(a) Geometric alignment" if big else "(a)  Geometric alignment"
    tb = "(b) Causal effect" if big else "(b)  Causal effect"
    _panel(a, df, "cosine", ta,
           "cosine" if flat else "cosine to target" if short else "cosine to target-language",
           (0.5, 1.02), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
           ("left", "right" if flat else "upper right" if legend else "above", "right"), fs=fs,
           xlabels=not legend, title_fs=tfs, label_every=le, label_from=1,
           x_left=-0.95 if flat else -0.6)   # room for the Raw label beside the tick labels
    if lift_percent:
        # same unit and rounding as the Delta column of Table tab-steering-results
        d = df.assign(lift=df["lift"] * 100)
        _panel(b, d, "lift", tb, "lift (%)" if big else "lift over baseline (%)",
               (0, 64), [0, 10, 20, 30, 40, 50, 60], ("above", "below", "left"),
               fs=fs, fmt="{:+.0f}", xlabels=not legend, title_fs=tfs, label_every=le)
    else:
        _panel(b, df, "lift", tb,
               "lift over baseline" if short else "lift over no intervention",
               (0.0, 0.64), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], ("above", "below", "left"),
               fs=fs, xlabels=not legend, title_fs=tfs)
    if legend:
        handles = [Line2D([], [], ls="", marker="o", ms=5.5 * fs ** 0.5, color=COLORS[v],
                          markeredgecolor="white") for v in VARIANTS]
        fig.legend(handles, [DISPLAY[v] for v in VARIANTS], loc="lower center", ncol=3,
                   frameon=False, fontsize=6.3 * fs, handletextpad=0.2, columnspacing=1.2,
                   bbox_to_anchor=(0.5, 0.0), labelcolor=INK)
        fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.11, 1, 1))
    else:
        fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path,
                   default=ROOT / "figures" / "steering-dissociation",
                   help="output stem; .pdf/.png/.csv are appended")
    p.add_argument("--figsize", type=float, nargs=2, default=(3.37, 2.39),
                   metavar=("W", "H"), help="inches; 3.37 = ACL single column")
    p.add_argument("--font_scale", type=float, default=1.0, help="multiply every font size")
    p.add_argument("--legend", action="store_true",
                   help="name the three variants in a legend instead of x tick labels")
    p.add_argument("--lift_percent", action="store_true",
                   help="panel (b) in percent with signed labels, as in the steering table")
    p.add_argument("--rotation_fit", choices=["loo", "all"], default="loo",
                   help="map behind the Rotated cosine: leave-one-emotion-out (paper figure) or "
                        "fitted on all 20 emotions, as the steered Rotated arm is")
    args = p.parse_args()

    df = collect(loo=args.rotation_fit == "loo")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.4f")
    print(df.groupby("variant", sort=False)[["cosine", "lift"]].mean().round(3))
    plot(df, args.out, tuple(args.figsize), args.font_scale, args.legend, args.lift_percent)
    print(f"wrote {args.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
