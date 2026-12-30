#!/usr/bin/env python
"""Draw per-language PCA panels for selected model tags.

Default outputs:
    figures/within-pca-grid-{model_tag}.png
    figures/within-pca-grid-{model_tag}.pdf

With ``--compact-pages``, the ten paper models are arranged across multi-model
appendix figures (default 4/3/3 models; the paper's Figs. 13-14 use
``--page-model-counts 5 5 --row-height 0.8``) and written to:
    figures/within-pca-grid-all-models-{1,2,3}.png
    figures/within-pca-grid-all-models-{1,2,3}.pdf

By default this script is strict: every requested model must have vectors for
all 14 languages before any figure is written. Use --allow-missing for a draft
figure with missing panels marked explicitly.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import math
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
from scipy.stats import pearsonr

from src import PROJECT_ROOT
from src.emotion_metadata import EMOTION_METADATA


LANGUAGES = (
    "en", "nl", "de", "fr", "it", "pt", "es", "ps", "zh", "ja", "ko", "ar", "sw",
    "yo",
)
LANGUAGE_NAMES = {
    "en": "English",
    "nl": "Dutch",
    "de": "German",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "es": "Spanish",
    "ps": "Pashto",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "sw": "Swahili",
    "yo": "Yoruba",
}
PANEL_ROWS = 5
PANEL_COLS = 3

DEFAULT_MODELS = (
    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "Ministral-3-14B-Instruct-2512-BF16",
    "Ministral-3-8B-Instruct-2512-BF16",
    "Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct",
)
COMPACT_DEFAULT_MODELS = (
    "Ministral-3-14B-Instruct-2512-BF16",
    "Ministral-3-8B-Instruct-2512-BF16",
    "gemma-4-E4B-it",
    "gemma-4-E2B-it",
    "Qwen2.5-7B-Instruct",
    "Qwen2.5-3B-Instruct",
    "Qwen3-8B",
    "Qwen3-4B",
    "Qwen3-1.7B",
    "Qwen3-0.6B",
)
MODEL_NAMES = {
    "gemma-4-E2B-it": "Gemma 4 E2B",
    "gemma-4-E4B-it": "Gemma 4 E4B",
    "Ministral-3-14B-Instruct-2512-BF16": "Ministral 3 14B",
    "Ministral-3-8B-Instruct-2512-BF16": "Ministral 3 8B",
    "Qwen2.5-3B-Instruct": "Qwen 2.5 3B",
    "Qwen2.5-7B-Instruct": "Qwen 2.5 7B",
    "Qwen3-0.6B": "Qwen 3 0.6B",
    "Qwen3-1.7B": "Qwen 3 1.7B",
    "Qwen3-4B": "Qwen 3 4B",
    "Qwen3-8B": "Qwen 3 8B",
}

POSITIVE_COLOR = "#c0392b"
NEGATIVE_COLOR = "#2c5f9e"
NEUTRAL_COLOR = "#7f7f7f"
POINT_SIZE_GRID_MIN = 8
POINT_SIZE_GRID_MAX = 35
COMPACT_POINT_SCALE = 0.58
COMPACT_PAGE_MODEL_COUNTS = (4, 3, 3)
COMPACT_LANGUAGE_COLS = 7


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Model tags under outputs/<language>/vectors/. Defaults to the six "
            "legacy report models, or all ten paper models with --compact-pages."
        ),
    )
    p.add_argument(
        "--languages",
        nargs="+",
        default=list(LANGUAGES),
        help="Language codes to include, in panel order.",
    )
    p.add_argument(
        "--outputs-root",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Root containing outputs/<language>/vectors/<model>/emotion_vectors.pkl.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Defaults to figures for legacy "
            "per-model plots and figures for compact pages."
        ),
    )
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--panel-rows", type=int, default=PANEL_ROWS)
    p.add_argument("--panel-cols", type=int, default=PANEL_COLS)
    p.add_argument(
        "--formats",
        nargs="+",
        choices=["png", "pdf"],
        default=["png", "pdf"],
        help="Figure formats to write.",
    )
    p.add_argument(
        "--allow-missing",
        action="store_true",
        help="Draw placeholder panels for missing vectors instead of stopping.",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Only validate required vector files; do not draw figures.",
    )
    p.add_argument(
        "--compact-pages",
        action="store_true",
        help=(
            "Write multi-model appendix pages instead of one full-page figure "
            "per model."
        ),
    )
    p.add_argument(
        "--page-model-counts",
        nargs="+",
        type=int,
        default=list(COMPACT_PAGE_MODEL_COUNTS),
        help="Number of models on each compact page (default: 4 3 3).",
    )
    p.add_argument(
        "--language-cols",
        type=int,
        default=COMPACT_LANGUAGE_COLS,
        help="Language panels per compact row (default: 7).",
    )
    p.add_argument(
        "--row-height",
        type=float,
        default=0.88,
        help="Height in inches of one row of language panels on a compact page (default: 0.88).",
    )
    return p.parse_args()


def selected_models(args: argparse.Namespace) -> list[str]:
    if args.models is not None:
        return list(args.models)
    defaults = COMPACT_DEFAULT_MODELS if args.compact_pages else DEFAULT_MODELS
    return list(defaults)


def selected_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    if args.compact_pages:
        return PROJECT_ROOT / "figures"
    return PROJECT_ROOT / "figures"


def vector_path(outputs_root: Path, language: str, model_tag: str) -> Path:
    return outputs_root / language / "vectors" / model_tag / "emotion_vectors.pkl"


def missing_vectors(outputs_root: Path, languages: list[str], models: list[str]) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    for model_tag in models:
        absent = [
            language
            for language in languages
            if not vector_path(outputs_root, language, model_tag).exists()
        ]
        if absent:
            missing[model_tag] = absent
    return missing


def load_vectors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict) or "vectors" not in payload:
        raise ValueError(f"{path} does not look like an emotion_vectors.pkl payload.")
    return payload["vectors"]


def pca_2d(vectors: dict[str, np.ndarray], emotions: list[str]) -> np.ndarray:
    matrix = np.stack([vectors[emotion] for emotion in emotions], axis=0).astype(np.float64)
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    coords = u[:, :2] * s[:2]

    valence = np.array(
        [
            1.0 if EMOTION_METADATA[emotion]["valence"] == "positive" else -1.0
            for emotion in emotions
        ]
    )
    arousal = np.array(
        [float(EMOTION_METADATA[emotion]["arousal"]) for emotion in emotions]
    )
    if pearsonr(coords[:, 0], valence).statistic < 0:
        coords[:, 0] *= -1
    if pearsonr(coords[:, 1], arousal).statistic < 0:
        coords[:, 1] *= -1
    coords -= coords.mean(axis=0, keepdims=True)
    coords /= coords.std(axis=0, keepdims=True)
    return coords


def marker_size(emotion: str) -> float:
    """Map an emotion's arousal to the long-paper grid marker area."""
    arousal = float(EMOTION_METADATA[emotion]["arousal"])
    return marker_size_for_arousal(arousal)


def emotion_color(emotion: str) -> str:
    valence = str(EMOTION_METADATA.get(emotion, {}).get("valence", "neutral"))
    if valence == "positive":
        return POSITIVE_COLOR
    if valence == "negative":
        return NEGATIVE_COLOR
    return NEUTRAL_COLOR


def draw_missing_panel(ax, language: str) -> None:
    ax.set_title(LANGUAGE_NAMES.get(language, language) + " (n/a)", fontsize=8.5)
    ax.text(
        0.5,
        0.5,
        "missing",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=8,
        color="#888888",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#dddddd")
        spine.set_linewidth(0.6)


def draw_language_panel(ax, vectors: dict[str, np.ndarray], language: str) -> None:
    emotions = list(vectors)
    coords = pca_2d(vectors, emotions)
    for (x, y), emotion in zip(coords, emotions):
        ax.scatter(
            x,
            y,
            c=emotion_color(emotion),
            s=marker_size(emotion),
            zorder=3,
            edgecolors="white",
            linewidths=0.5,
        )

    limit = np.abs(coords).max() * 1.2
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("auto")
    ax.set_title(LANGUAGE_NAMES.get(language, language), fontsize=8.5, pad=3)
    ax.axhline(0, color="#d0d0d0", lw=0.7, zorder=0)
    ax.axvline(0, color="#d0d0d0", lw=0.7, zorder=0)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.tick_params(axis="both", labelsize=4.5, length=3, colors="#a8a8a8")
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#d0d0d0")


# Compact appendix pages are drawn at the printed width (\textwidth, 455 pt), so the font
# sizes are page points.
COMPACT_WIDTH = 6.3
COMPACT_TITLE_FS = 7.5


def compact_legend_handles() -> list[Line2D]:
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            label="positive",
            markerfacecolor=POSITIVE_COLOR,
            markeredgecolor="white",
            markersize=4.5,
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            label="negative",
            markerfacecolor=NEGATIVE_COLOR,
            markeredgecolor="white",
            markersize=4.5,
        ),
    ]
    for level, label in zip(
        [0.2, 0.5, 0.9],
        ["arousal low", "medium", "high"],
    ):
        size = marker_size_for_arousal(level) * COMPACT_POINT_SCALE
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                label=label,
                markerfacecolor="#888888",
                markeredgecolor="white",
                markersize=math.sqrt(size),
            )
        )
    return handles


def marker_size_for_arousal(arousal: float) -> float:
    return POINT_SIZE_GRID_MIN + arousal * (
        POINT_SIZE_GRID_MAX - POINT_SIZE_GRID_MIN
    )


def draw_compact_language_panel(
    ax,
    coords: np.ndarray,
    emotions: list[str],
    language: str,
    *,
    x_limit: float,
    y_limit: float,
) -> None:
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=[emotion_color(emotion) for emotion in emotions],
        s=[marker_size(emotion) * COMPACT_POINT_SCALE for emotion in emotions],
        zorder=3,
        edgecolors="white",
        linewidths=0.25,
    )
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_title(language.upper(), fontsize=COMPACT_TITLE_FS, pad=1.2)
    ax.axhline(0, color="#d8d8d8", lw=0.4, zorder=0)
    ax.axvline(0, color="#d8d8d8", lw=0.4, zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#fcfcfc")
    for spine in ax.spines.values():
        spine.set_color("#d0d0d0")
        spine.set_linewidth(0.4)


def build_compact_figure(
    outputs_root: Path,
    model_tags: list[str],
    languages: list[str],
    *,
    language_cols: int = COMPACT_LANGUAGE_COLS,
    row_height: float = 0.88,
) -> plt.Figure:
    if not model_tags:
        raise ValueError("A compact page needs at least one model.")
    if not languages:
        raise ValueError("A compact page needs at least one language.")
    if language_cols < 1:
        raise ValueError("language_cols must be positive.")

    panel_data: dict[tuple[str, str], tuple[list[str], np.ndarray] | None] = {}
    all_coords: list[np.ndarray] = []
    for model_tag in model_tags:
        for language in languages:
            path = vector_path(outputs_root, language, model_tag)
            if not path.exists():
                panel_data[(model_tag, language)] = None
                continue
            vectors = load_vectors(path)
            emotions = list(vectors)
            coords = pca_2d(vectors, emotions)
            panel_data[(model_tag, language)] = (emotions, coords)
            all_coords.append(coords)

    if all_coords:
        stacked = np.concatenate(all_coords, axis=0)
        x_limit = max(2.0, float(np.abs(stacked[:, 0]).max()) * 1.08)
        y_limit = max(2.0, float(np.abs(stacked[:, 1]).max()) * 1.08)
    else:
        x_limit = y_limit = 2.0

    language_rows = math.ceil(len(languages) / language_cols)
    block_height = row_height * language_rows + 0.20
    figure_height = len(model_tags) * block_height + 0.52
    fig = plt.figure(figsize=(COMPACT_WIDTH, figure_height))
    outer = fig.add_gridspec(
        len(model_tags),
        1,
        left=0.055,
        right=0.995,
        top=0.985,
        bottom=0.075,
        hspace=0.55,
    )

    for model_index, model_tag in enumerate(model_tags):
        inner = outer[model_index].subgridspec(
            language_rows,
            language_cols,
            wspace=0.13,
            hspace=0.40,
        )
        model_axes = []
        for language_index, language in enumerate(languages):
            row, col = divmod(language_index, language_cols)
            ax = fig.add_subplot(inner[row, col])
            model_axes.append(ax)
            data = panel_data[(model_tag, language)]
            if data is None:
                draw_missing_panel(ax, language)
                ax.set_title(language.upper() + " (n/a)", fontsize=COMPACT_TITLE_FS, pad=1.2)
                continue
            emotions, coords = data
            draw_compact_language_panel(
                ax,
                coords,
                emotions,
                language,
                x_limit=x_limit,
                y_limit=y_limit,
            )

        model_axes[0].text(
            0.0,
            1.36,
            MODEL_NAMES.get(model_tag, model_tag),
            transform=model_axes[0].transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            fontweight="semibold",
            clip_on=False,
        )

    fig.text(0.012, 0.52, "PC2", rotation=90, ha="center", va="center", fontsize=8.5)
    fig.text(0.52, 0.05, "PC1", ha="center", va="center", fontsize=8.5)
    fig.legend(
        handles=compact_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=5,
        fontsize=8.5,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.9,
    )
    return fig


def draw_compact_pages(
    outputs_root: Path,
    output_dir: Path,
    model_tags: list[str],
    languages: list[str],
    *,
    dpi: int,
    formats: list[str],
    page_model_counts: list[int],
    language_cols: int = COMPACT_LANGUAGE_COLS,
    row_height: float = 0.88,
) -> list[Path]:
    if any(count < 1 for count in page_model_counts):
        raise ValueError("Every compact page model count must be positive.")
    if sum(page_model_counts) != len(model_tags):
        raise ValueError(
            "Compact page model counts must sum to the number of models "
            f"({sum(page_model_counts)} != {len(model_tags)})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    start = 0
    for page_number, count in enumerate(page_model_counts, start=1):
        page_models = model_tags[start : start + count]
        start += count
        fig = build_compact_figure(
            outputs_root,
            page_models,
            languages,
            language_cols=language_cols,
            row_height=row_height,
        )
        stem = f"within-pca-grid-all-models-{page_number}"
        if "png" in formats:
            png_path = output_dir / f"{stem}.png"
            fig.savefig(png_path, bbox_inches="tight", dpi=dpi, facecolor="white")
            written.append(png_path)
        if "pdf" in formats:
            pdf_path = output_dir / f"{stem}.pdf"
            fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
            written.append(pdf_path)
        plt.close(fig)
    return written


def build_model_figure(
    outputs_root: Path,
    model_tag: str,
    languages: list[str],
    *,
    panel_rows: int,
    panel_cols: int,
) -> plt.Figure:
    if panel_rows * panel_cols < len(languages):
        raise ValueError(
            f"Panel grid {panel_rows}x{panel_cols} has only "
            f"{panel_rows * panel_cols} slots for {len(languages)} languages."
        )

    fig, axes = plt.subplots(
        panel_rows,
        panel_cols,
        figsize=(8.6, 9.6),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for ax, language in zip(axes_flat, languages):
        path = vector_path(outputs_root, language, model_tag)
        if not path.exists():
            draw_missing_panel(ax, language)
            continue
        draw_language_panel(ax, load_vectors(path), language)

    for idx in range(len(languages), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.supxlabel("PC1", fontsize=9, y=0.055)
    fig.supylabel("PC2", fontsize=9, x=0.04)

    legend_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            label="positive",
            markerfacecolor=POSITIVE_COLOR,
            markeredgecolor="white",
            markersize=6,
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            label="negative",
            markerfacecolor=NEGATIVE_COLOR,
            markeredgecolor="white",
            markersize=6,
        ),
    ]
    for level, label in zip(
        [0.2, 0.5, 0.9],
        ["arousal low", "medium", "high"],
    ):
        size = POINT_SIZE_GRID_MIN + level * (
            POINT_SIZE_GRID_MAX - POINT_SIZE_GRID_MIN
        )
        legend_handles.append(
            axes_flat[0].scatter(
                [],
                [],
                s=size,
                color="#888888",
                edgecolors="white",
                linewidths=0.5,
                label=label,
            )
        )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=5,
        fontsize=7,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    fig.suptitle(MODEL_NAMES.get(model_tag, model_tag), fontsize=10, y=0.995)
    fig.tight_layout(rect=[0.03, 0.025, 1, 0.99])
    return fig


def draw_model(
    outputs_root: Path,
    output_dir: Path,
    model_tag: str,
    languages: list[str],
    *,
    dpi: int,
    panel_rows: int,
    panel_cols: int,
    formats: list[str],
) -> list[Path]:
    fig = build_model_figure(
        outputs_root,
        model_tag,
        languages,
        panel_rows=panel_rows,
        panel_cols=panel_cols,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if "png" in formats:
        png_path = output_dir / f"within-pca-grid-{model_tag}.png"
        fig.savefig(png_path, bbox_inches="tight", dpi=dpi, facecolor="white")
        written.append(png_path)
    if "pdf" in formats:
        pdf_path = output_dir / f"within-pca-grid-{model_tag}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        written.append(pdf_path)
    plt.close(fig)
    return written


def format_missing(missing: dict[str, list[str]]) -> str:
    lines = ["Missing vector files:"]
    for model_tag, languages in missing.items():
        lines.append(f"  {model_tag}: {', '.join(languages)}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    outputs_root = args.outputs_root.resolve()
    output_dir = selected_output_dir(args).resolve()
    models = selected_models(args)
    languages = list(args.languages)

    missing = missing_vectors(outputs_root, languages, models)
    if missing:
        print(format_missing(missing))
        if not args.allow_missing:
            raise SystemExit("Refusing to draw incomplete panels. Re-run with --allow-missing for drafts.")

    if args.check_only:
        if not missing:
            print("All requested vector files are present.")
        return

    if args.compact_pages:
        out_paths = draw_compact_pages(
            outputs_root,
            output_dir,
            models,
            languages,
            dpi=args.dpi,
            formats=list(args.formats),
            page_model_counts=list(args.page_model_counts),
            language_cols=args.language_cols,
            row_height=args.row_height,
        )
        for out_path in out_paths:
            print(f"Wrote {out_path}")
        return

    for model_tag in models:
        out_paths = draw_model(
            outputs_root,
            output_dir,
            model_tag,
            languages,
            dpi=args.dpi,
            panel_rows=args.panel_rows,
            panel_cols=args.panel_cols,
            formats=list(args.formats),
        )
        for out_path in out_paths:
            print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
