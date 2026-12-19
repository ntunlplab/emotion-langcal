#!/usr/bin/env python
"""Draw report-style full layerwise transfer figures for selected models.

This mirrors reports/full-layerwise-transfer.png: a 5-column grid with one
panel per train language, test-language curves in a shared legend, and both
PNG/PDF written to reports/full-probe-{model_tag}.{png,pdf}.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import PROJECT_ROOT


LANGUAGES = ("en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps")

DEFAULT_MODELS = (
    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "Ministral-3-8B-Instruct-2512-BF16",
    "Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct",
)

LEGEND_ORDER = ("nl", "en", "fr", "de", "it", "pt", "es", "zh", "ja", "ko", "ar", "ps", "sw", "yo")

LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Chinese",
    "ko": "Korean",
    "ja": "Japanese",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "es": "Spanish",
    "ar": "Arabic",
    "it": "Italian",
    "nl": "Dutch",
    "sw": "Swahili",
    "yo": "Yoruba",
    "ps": "Pashto",
}

LANGUAGE_COLORS = {
    "nl": "#08306b",
    "en": "#08519c",
    "fr": "#2171b5",
    "de": "#4292c6",
    "it": "#6baed6",
    "pt": "#9ecae1",
    "es": "#c6dbef",
    "zh": "#a50f15",
    "ja": "#cb181d",
    "ko": "#fb6a4a",
    "ar": "#006d2c",
    "sw": "#31a354",
    "yo": "#a1d99b",
    "ps": "#6a51a3",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--outputs-root", type=Path, default=PROJECT_ROOT / "outputs")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    p.add_argument("--metric", default="macro_f1")
    p.add_argument("--feature-norm", default="standardize")
    p.add_argument("--center", default="none")
    p.add_argument("--ncols", type=int, default=5)
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--check-only", action="store_true")
    return p.parse_args()


def csv_path(outputs_root: Path, model_tag: str) -> Path:
    return outputs_root / "cross_language" / model_tag / "probing" / "results_layerwise.csv"


def load_filtered(args: argparse.Namespace, model_tag: str) -> pd.DataFrame:
    path = csv_path(args.outputs_root, model_tag)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"train_language", "test_language", "layer", "relative_depth", "feature_norm", "center", "n_classes", args.metric}
    missing_cols = sorted(required.difference(df.columns))
    if missing_cols:
        raise ValueError(f"{path} is missing columns: {missing_cols}")
    df = df[(df["feature_norm"] == args.feature_norm) & (df["center"] == args.center)].copy()
    if df.empty:
        raise ValueError(
            f"No rows for {model_tag} with feature_norm={args.feature_norm}, center={args.center}."
        )
    return df


def validate_complete(df: pd.DataFrame, model_tag: str) -> None:
    train_langs = list(dict.fromkeys(df["train_language"].tolist()))
    test_langs = list(dict.fromkeys(df["test_language"].tolist()))
    pairs = set(zip(df["train_language"], df["test_language"]))
    missing_pairs = [(train, test) for train in LANGUAGES for test in LANGUAGES if (train, test) not in pairs]
    if train_langs != list(LANGUAGES):
        raise ValueError(f"{model_tag} train language order/count differs: {train_langs}")
    if test_langs != list(LANGUAGES):
        raise ValueError(f"{model_tag} test language order/count differs: {test_langs}")
    if missing_pairs:
        shown = ", ".join(f"{a}->{b}" for a, b in missing_pairs[:12])
        raise ValueError(f"{model_tag} missing train/test pairs: {shown}")


def plot_model(
    df: pd.DataFrame,
    *,
    model_tag: str,
    metric: str,
    out_dir: Path,
    ncols: int,
    dpi: int,
) -> tuple[Path, Path]:
    nrows = int(np.ceil(len(LANGUAGES) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(28.8, 15.2),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    axes_flat = axes.ravel()

    legend_handles = {}
    for idx, train_lang in enumerate(LANGUAGES):
        ax = axes_flat[idx]
        sub = df[df["train_language"] == train_lang]
        for test_lang in LEGEND_ORDER:
            line = sub[sub["test_language"] == test_lang].sort_values("layer")
            if line.empty:
                continue
            (handle,) = ax.plot(
                line["relative_depth"],
                line[metric],
                color=LANGUAGE_COLORS[test_lang],
                marker="o",
                markersize=4.0,
                linewidth=2.1,
                alpha=0.95,
                label=LANGUAGE_NAMES[test_lang],
            )
            legend_handles.setdefault(test_lang, handle)

        chance = float((1.0 / sub["n_classes"]).mean()) if not sub.empty else 0.05
        chance_handle = ax.axhline(chance, color="#6f6f6f", linestyle="--", linewidth=1.6)
        legend_handles.setdefault("chance", chance_handle)

        row, col = divmod(idx, ncols)
        ax.set_title(f"train={LANGUAGE_NAMES[train_lang]}", fontsize=17, pad=7)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25, linewidth=0.8)
        ax.tick_params(axis="both", labelsize=13)
        if col == 0:
            ax.set_ylabel(metric, fontsize=16)
        if row == nrows - 1:
            ax.set_xlabel("relative depth", fontsize=15)

    for idx in range(len(LANGUAGES), nrows * ncols):
        axes_flat[idx].axis("off")

    handles = [legend_handles[lang] for lang in LEGEND_ORDER if lang in legend_handles]
    labels = [LANGUAGE_NAMES[lang] for lang in LEGEND_ORDER if lang in legend_handles]
    if "chance" in legend_handles:
        handles.append(legend_handles["chance"])
        labels.append("random")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=24,
        handlelength=1.8,
        columnspacing=1.7,
        handletextpad=0.5,
        bbox_to_anchor=(0.5, 0.03),
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.96, bottom=0.22, wspace=0.17, hspace=0.32)

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"full-probe-{model_tag}.png"
    pdf_path = out_dir / f"full-probe-{model_tag}.pdf"
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    args.outputs_root = args.outputs_root.resolve()
    args.output_dir = args.output_dir.resolve()

    frames: dict[str, pd.DataFrame] = {}
    for model_tag in args.models:
        df = load_filtered(args, model_tag)
        validate_complete(df, model_tag)
        frames[model_tag] = df
        print(
            f"OK {model_tag}: {df['layer'].nunique()} layers, "
            f"{df['train_language'].nunique()} train languages, {df['test_language'].nunique()} test languages"
        )

    if args.check_only:
        return

    for model_tag, df in frames.items():
        png_path, pdf_path = plot_model(
            df,
            model_tag=model_tag,
            metric=args.metric,
            out_dir=args.output_dir,
            ncols=args.ncols,
            dpi=args.dpi,
        )
        print(f"Wrote {png_path}")
        print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
