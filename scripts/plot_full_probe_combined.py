#!/usr/bin/env python
"""Paper appendix figures `full-probe-all-models-{1,2}`: layerwise cross-lingual probe
transfer of several models in one figure, so the ten models fill two pages instead of
one figure* each.

Each model is a block of 2 x 7 panels, one per training language, with one curve per
test language and the chance line; one legend is shared by the whole figure. Colours,
language order, and data selection (macro-F1, standardized features, no centering) are
those of plot_full_probe_transfer_reports.py, whose loaders are reused. Each model's CSV
is taken from whichever of analysis/ or outputs/ holds its 14-language run.

    python scripts/plot_full_probe_combined.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import PROJECT_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_full_probe_transfer_reports as R  # noqa: E402

PAGES = (
    ("Ministral-3-14B-Instruct-2512-BF16", "Ministral-3-8B-Instruct-2512-BF16", "gemma-4-E4B-it",
     "gemma-4-E2B-it", "Qwen2.5-7B-Instruct"),
    ("Qwen2.5-3B-Instruct", "Qwen3-8B", "Qwen3-4B", "Qwen3-1.7B", "Qwen3-0.6B"),
)
NAMES = {
    "Ministral-3-14B-Instruct-2512-BF16": "Ministral-3 14B", "Ministral-3-8B-Instruct-2512-BF16": "Ministral-3 8B",
    "gemma-4-E4B-it": "Gemma-4 E4B", "gemma-4-E2B-it": "Gemma-4 E2B", "Qwen2.5-7B-Instruct": "Qwen-2.5 7B",
    "Qwen2.5-3B-Instruct": "Qwen-2.5 3B", "Qwen3-8B": "Qwen-3 8B", "Qwen3-4B": "Qwen-3 4B",
    "Qwen3-1.7B": "Qwen-3 1.7B", "Qwen3-0.6B": "Qwen-3 0.6B",
}
NCOLS = 7


def load(tag: str, args) -> pd.DataFrame:
    for root in ("analysis", "outputs"):
        args.outputs_root = PROJECT_ROOT / root
        try:
            df = R.load_filtered(args, tag)
        except FileNotFoundError:
            continue
        if set(df.test_language) >= set(R.LANGUAGES):
            R.validate_complete(df, tag)
            return df
    raise SystemExit(f"no 14-language probing results for {tag}")


def draw(frames: list[tuple[str, pd.DataFrame]], out: Path, width: float, row_height: float) -> None:
    nrows = 2 * len(frames)
    H = row_height * nrows + 1.05          # inches; 1.05 holds the x label and the legend
    fig = plt.figure(figsize=(width, H))
    outer = fig.add_gridspec(len(frames), 1, left=0.055, right=0.995, top=1 - 0.05 / H,
                             bottom=0.88 / H, hspace=0.42)
    handles = {}
    for m, (tag, df) in enumerate(frames):
        inner = outer[m].subgridspec(2, NCOLS, wspace=0.12, hspace=0.48)
        for i, train in enumerate(R.LANGUAGES):
            r, c = divmod(i, NCOLS)
            ax = fig.add_subplot(inner[r, c])
            sub = df[df.train_language == train]
            for test in R.LEGEND_ORDER:
                line = sub[sub.test_language == test].sort_values("layer")
                if line.empty:
                    continue
                (h,) = ax.plot(line.relative_depth, line[args.metric], color=R.LANGUAGE_COLORS[test],
                               lw=0.75, alpha=0.95)
                handles.setdefault(test, h)
            chance = float((1.0 / sub.n_classes).mean())
            handles.setdefault("chance", ax.axhline(chance, color="#6f6f6f", ls="--", lw=0.6))
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.grid(alpha=0.25, lw=0.4)
            ax.tick_params(labelsize=6.5, length=1.5, pad=1)
            if c:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels(["0", ".5", "1"])
            ax.set_title(R.LANGUAGE_NAMES[train], fontsize=7.5, pad=1.5)
            if i == 0:
                ax.text(0.0, 1.40, NAMES[tag], transform=ax.transAxes, fontsize=9,
                        fontweight="semibold", va="bottom")
    fig.text(0.008, 0.52, "macro-F1", rotation=90, ha="center", va="center", fontsize=8.5)
    fig.text(0.525, 0.62 / H, "relative depth", ha="center", va="bottom", fontsize=8.5)
    order = [l for l in R.LEGEND_ORDER if l in handles]
    fig.legend([handles[l] for l in order] + [handles["chance"]],
               [R.LANGUAGE_NAMES[l] for l in order] + ["chance"], loc="lower center", ncol=5,
               fontsize=8.5, frameon=False, handlelength=1.6, columnspacing=1.2, borderaxespad=0.1,
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "figures")
    # 6.3 in is the printed text width (455 pt), so the font sizes above are page points
    p.add_argument("--width", type=float, default=6.3)
    p.add_argument("--row-height", type=float, default=0.74)
    p.add_argument("--metric", default="macro_f1")
    p.add_argument("--feature-norm", default="standardize")
    p.add_argument("--center", default="none")
    args = p.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    for k, tags in enumerate(PAGES, start=1):
        frames = [(t, load(t, args)) for t in tags]
        out = args.out_dir / f"full-probe-all-models-{k}"
        draw(frames, out, args.width, args.row_height)
        print("wrote", out.with_suffix(".pdf"))
