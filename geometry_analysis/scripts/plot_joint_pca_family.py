#!/usr/bin/env python
"""Joint cross-language PCA with compact long-paper legends.

`scripts/09_cross_language_geometry.py` writes `joint_pca_scatter.png` with a
categorical rainbow over languages, which says nothing about which languages are
related. The published overlay (`reports/pca-all-ling.pdf`) instead uses one hue
per family with a light-to-dark ramp inside it -- blues for Indo-European, reds
for CJK, greens for Afro-Asiatic / Niger-Congo. That palette is the same one
`scripts/plot_full_probe_transfer_reports.py` carries in LANGUAGE_COLORS, so
this script reuses it and only adds Pashto.

Pashto is Indo-Iranian, i.e. Indo-European, but it gets purple rather than
another blue: the whole point of the figure is whether languages land where
their family says they should, and pre-colouring it as a European language would
beg that question. Marker shape still encodes valence, as in the published
figure.

PCA is fitted with 09's own `joint_pca_dataframe`, so coordinates match what 09
writes; only the drawing differs. `--center-by-language` gives the
language-centered variant (09's `language_centered_joint_pca_scatter.png`).

Default outputs are PDF-only long-paper figures.

Usage:
    python geometry_analysis/scripts/plot_joint_pca_family.py \
      --models gemma-4-E2B-it:gemma,e2b --output-dir "figures"
    # the paper's Figure 2 panel (b)
    python geometry_analysis/scripts/plot_joint_pca_family.py --compact \
      --models Ministral-3-14B-Instruct-2512-BF16:ministral,large --output-dir "figures"
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as ml
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = PROJECT_ROOT / "scripts" / "09_cross_language_geometry.py"
REPORT = PROJECT_ROOT / "scripts" / "plot_full_probe_transfer_reports.py"

# Family -> languages, in the light-to-dark order the palette assumes.
FAMILIES = [
    ("IE: Germanic", ["nl", "en", "de"]),
    ("IE: Romance", ["fr", "it", "pt", "es"]),
    ("IE: Indo-Iranian", ["ps"]),
    ("CJK", ["zh", "ja", "ko"]),
    ("Afro-Asiatic /\nNiger-Congo", ["ar", "sw", "yo"]),
]
EXTRA_COLORS = {"ps": "#54278f"}
LANGUAGE_ROWS = [
    ["nl", "en", "de", "fr", "it", "pt", "es"],
    ["ps", "zh", "ja", "ko", "ar", "sw", "yo"],
]
LANGUAGE_ORDER = [language for row in LANGUAGE_ROWS for language in row]
RAW_VALENCE_MARKERS = {
    "positive": "^",
    "negative": "v",
    "neutral": "o",
}
CENTERED_VALENCE_MARKERS = {
    "positive": "o",
    "negative": "^",
    "neutral": "s",
}
RAW_FIGURE_SIZE = (7.6, 5.7)
CENTERED_FIGURE_SIZE = (12.5, 8.5)
RAW_XLABEL_LEGEND_GAP_POINTS = 5.71
RAW_LEGEND_GAPS_POINTS = (1.4275, 1.16)
CENTERED_XLABEL_LEGEND_GAP_POINTS = 7.23
CENTERED_LEGEND_GAPS_POINTS = (3.615, 3.035)


def load_module(path: Path, name: str):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Register before exec: 09 uses @dataclass, and dataclasses resolves field
    # types through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_model_spec(spec: str) -> tuple[str, str, str]:
    tag, _, fs = spec.partition(":")
    family, _, scale = fs.partition(",")
    if not (tag and family and scale):
        raise SystemExit(f"Bad --models entry {spec!r}; expected tag:family,scale")
    return tag, family, scale


def _add_bottom_legends(
    fig: plt.Figure,
    colors: dict[str, str],
    valence_markers: dict[str, str],
    *,
    font_scale: float = 1.0,
    legend_fontsize: float | None = None,
) -> None:
    valence_fontsize = legend_fontsize or 9 * font_scale
    language_fontsize = legend_fontsize or 8 * font_scale
    valence_handles = [
        ml.Line2D(
            [],
            [],
            marker=valence_markers[valence],
            linestyle="",
            markerfacecolor="#888888",
            markeredgecolor="black",
            markeredgewidth=0.35,
            markersize=7,
            label=valence,
        )
        for valence in ("positive", "negative")
    ]
    fig.legend(
        handles=valence_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=2,
        frameon=False, borderpad=0,
        fontsize=valence_fontsize,
        handletextpad=0.5,
        columnspacing=1.4,
    )

    for languages, y_position in zip(LANGUAGE_ROWS, (0.058, 0.014)):
        handles = [
            ml.Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor=colors[language],
                markeredgecolor="black",
                markeredgewidth=0.35,
                markersize=6,
                label=language,
            )
            for language in languages
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, y_position),
            ncol=len(languages),
            frameon=False,  borderpad=0,
            fontsize=language_fontsize,
            handletextpad=0.3,
            columnspacing=0.7 if legend_fontsize is not None else 0.9,
        )


def _set_legend_edge_gaps(
    fig: plt.Figure,
    xlabel_gap_points: float,
    gaps_points: tuple[float, float],
) -> None:
    """Stack legends with exact gaps, including the bottom page margin."""
    _position_legends(fig, xlabel_gap_points, gaps_points)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    second_row_box = fig.legends[2].get_window_extent(renderer)
    target_bottom_pixels = gaps_points[1] * fig.dpi / 72.0
    vertical_shift = target_bottom_pixels - second_row_box.y0

    ax = fig.axes[0]
    position = ax.get_position()
    shift_fraction = vertical_shift / fig.bbox.height
    ax.set_position(
        [
            position.x0,
            position.y0 + shift_fraction,
            position.width,
            position.height - shift_fraction,
        ]
    )
    _position_legends(fig, xlabel_gap_points, gaps_points)


def _position_legends(
    fig: plt.Figure,
    xlabel_gap_points: float,
    gaps_points: tuple[float, float],
) -> None:
    """Position the legend stack downward from the x-axis label."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure_height_pixels = fig.bbox.height
    points_to_pixels = fig.dpi / 72.0
    valence_legend, first_row_legend, second_row_legend = fig.legends

    xlabel_box = fig.axes[0].xaxis.label.get_window_extent(renderer)
    valence_box = valence_legend.get_window_extent(renderer)
    desired_valence_y1 = (
        xlabel_box.y0 - xlabel_gap_points * points_to_pixels
    )
    valence_anchor_y = (
        valence_legend.get_bbox_to_anchor().y0 / figure_height_pixels
        + (desired_valence_y1 - valence_box.y1) / figure_height_pixels
    )
    valence_legend.set_bbox_to_anchor(
        (0.5, valence_anchor_y),
        transform=fig.transFigure,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    valence_box = valence_legend.get_window_extent(renderer)
    first_row_box = first_row_legend.get_window_extent(renderer)
    desired_first_row_y1 = (
        valence_box.y0 - gaps_points[0] * points_to_pixels
    )
    first_row_anchor_y = (
        first_row_legend.get_bbox_to_anchor().y0 / figure_height_pixels
        + (desired_first_row_y1 - first_row_box.y1) / figure_height_pixels
    )
    first_row_legend.set_bbox_to_anchor(
        (0.5, first_row_anchor_y),
        transform=fig.transFigure,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    first_row_box = first_row_legend.get_window_extent(renderer)
    second_row_box = second_row_legend.get_window_extent(renderer)
    desired_second_row_y1 = (
        first_row_box.y0 - gaps_points[1] * points_to_pixels
    )
    second_row_anchor_y = (
        second_row_legend.get_bbox_to_anchor().y0 / figure_height_pixels
        + (desired_second_row_y1 - second_row_box.y1) / figure_height_pixels
    )
    second_row_legend.set_bbox_to_anchor(
        (0.5, second_row_anchor_y),
        transform=fig.transFigure,
    )


def build_figure(
    df: pd.DataFrame,
    evr: tuple[float, float],
    colors: dict[str, str],
    *,
    center_by_language: bool,
) -> plt.Figure:
    """Build one title-free joint-PCA figure with bottom legends."""
    if center_by_language:
        figure_size = CENTERED_FIGURE_SIZE
        valence_markers = CENTERED_VALENCE_MARKERS
    else:
        figure_size = RAW_FIGURE_SIZE
        valence_markers = RAW_VALENCE_MARKERS

    fig, ax = plt.subplots(figsize=figure_size)
    ax.axhline(0, color="#8c8c8c", lw=0.8, zorder=0)
    ax.axvline(0, color="#8c8c8c", lw=0.8, zorder=0)

    for language in LANGUAGE_ORDER:
        language_df = df[df["language"] == language]
        if language_df.empty:
            continue
        for valence in ("positive", "negative", "neutral"):
            points = language_df[language_df["valence"] == valence]
            if points.empty:
                continue
            scatter_kwargs = {
                "s": 58,
                "marker": valence_markers[valence],
                "color": colors[language],
                "zorder": 3,
            }
            if center_by_language:
                scatter_kwargs.update(
                    edgecolors="white",
                    linewidths=0.6,
                    alpha=0.9,
                )
            else:
                alpha = (
                    points["alpha"].to_numpy()
                    if "alpha" in points
                    else 0.9
                )
                scatter_kwargs.update(
                    edgecolors="black",
                    linewidths=0.35,
                    alpha=alpha,
                )
            ax.scatter(points["pc1"], points["pc2"], **scatter_kwargs)

    label_fontsize = 10 if center_by_language else 20
    ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% var)", fontsize=label_fontsize)
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}% var)", fontsize=label_fontsize)
    ax.set_title("")
    ax.grid(color="#e6e6e6", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    _add_bottom_legends(
        fig,
        colors,
        valence_markers,
        font_scale=1.0 if center_by_language else 2.0,
        legend_fontsize=None if center_by_language else 19,
    )

    if center_by_language:
        fig.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.23)
        xlabel_gap = CENTERED_XLABEL_LEGEND_GAP_POINTS
        legend_gaps = CENTERED_LEGEND_GAPS_POINTS
        _set_legend_edge_gaps(fig, xlabel_gap, legend_gaps)
    else:
        fig.subplots_adjust(left=0.12, right=0.985, top=0.95, bottom=0.27)
        xlabel_gap = RAW_XLABEL_LEGEND_GAP_POINTS
        legend_gaps = RAW_LEGEND_GAPS_POINTS
        ax.tick_params(axis="both", labelsize=8, length=4, colors="#a8a8a8")
        for spine in ax.spines.values():
            spine.set_color("#d0d0d0")
        _position_legends(fig, xlabel_gap, legend_gaps)
    return fig


# Figure 2 panel (b) is drawn at its printed size, 0.30 of the 455 pt text width, so these
# font sizes are the point sizes on the page (see scripts/rq1_rerun/20_rq1_figures.py).
COMPACT_SIZE = (1.95, 1.95)
C_AXIS, C_TICK, C_LEGEND = 7.0, 5.5, 6.5


def build_compact_figure(df: pd.DataFrame, evr: tuple[float, float], colors: dict[str, str]) -> plt.Figure:
    """Raw joint PCA at print size, valence legend on one row and languages on two."""
    fig, ax = plt.subplots(figsize=COMPACT_SIZE)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.99, bottom=0.33)
    ax.axhline(0, color="#b0b0b0", lw=0.5, zorder=0)
    ax.axvline(0, color="#b0b0b0", lw=0.5, zorder=0)
    for language in LANGUAGE_ORDER:
        language_df = df[df["language"] == language]
        for valence in ("positive", "negative", "neutral"):
            points = language_df[language_df["valence"] == valence]
            if points.empty:
                continue
            alpha = points["alpha"].to_numpy() if "alpha" in points else 0.9
            ax.scatter(points["pc1"], points["pc2"], s=9, marker=RAW_VALENCE_MARKERS[valence],
                       color=colors[language], edgecolors="black", linewidths=0.2, alpha=alpha, zorder=3)
    ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% var)", fontsize=C_AXIS, labelpad=1.5)
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}% var)", fontsize=C_AXIS, labelpad=1.5)
    ax.grid(color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=C_TICK, length=2, pad=1.5, colors="#6b7076")
    for spine in ax.spines.values():
        spine.set_color("#d0d0d0")
    kw = dict(frameon=False, borderaxespad=0, fontsize=C_LEGEND, handletextpad=0.1, handlelength=0.9)
    vh = [ml.Line2D([], [], marker=RAW_VALENCE_MARKERS[v], ls="", markerfacecolor="#888888",
                    markeredgecolor="black", markeredgewidth=0.3, markersize=4.5, label=v)
          for v in ("positive", "negative")]
    # the lower middle of the joint space is empty, so the valence key sits inside the axes
    ax.legend(handles=vh, loc="lower left", bbox_to_anchor=(0.36, 0.02), ncol=1, labelspacing=0.2,
              borderpad=0.1, **kw)
    for languages, y in zip(LANGUAGE_ROWS, (0.075, 0.0)):
        hs = [ml.Line2D([], [], marker="o", ls="", markerfacecolor=colors[l], markeredgecolor="black",
                        markeredgewidth=0.3, markersize=4, label=l) for l in languages]
        fig.legend(handles=hs, loc="lower center", ncol=len(languages), bbox_to_anchor=(0.55, y),
                   columnspacing=0.45, **kw)
    return fig


def render_coordinate_csv(
    source: Path,
    output_dir: Path,
    colors: dict[str, str],
) -> Path:
    """Render one canonical coordinate CSV to a long-paper PDF."""
    df = pd.read_csv(source)
    evr = (
        float(df["pca_explained_variance_ratio_pc1"].iloc[0]),
        float(df["pca_explained_variance_ratio_pc2"].iloc[0]),
    )
    center_by_language = "langcentered" in source.stem
    fig = build_figure(
        df,
        evr,
        colors,
        center_by_language=center_by_language,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{source.stem}.pdf"
    fig.savefig(output, facecolor="white")
    plt.close(fig)
    return output


def plot_one(geo, colors, family: str, scale: str, args) -> None:
    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    emotions = geo.resolve_emotions(args.emotions)
    model_tag, vectors_by_lang, common_emotions, _ = geo.load_three_language_vectors(
        family, scale, args.variant, languages, emotions
    )
    out = geo.joint_pca_dataframe(
        vectors_by_lang,
        common_emotions,
        languages,
        model_tag,
        pca_type="language_centered_joint" if args.center_by_language else "joint",
        center_by_language=args.center_by_language,
    )
    df = out.coords
    evr = out.explained_variance_ratio

    if args.compact and not args.center_by_language:
        fig = build_compact_figure(df, evr, colors)
    else:
        fig = build_figure(
            df,
            evr,
            colors,
            center_by_language=args.center_by_language,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "langcentered" if args.center_by_language else "raw"
    output = out_dir / f"joint-pca-family-{suffix}-{model_tag}.pdf"
    if args.compact:
        fig.savefig(output, facecolor="white", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(output.with_suffix(".png"), facecolor="white", dpi=250, bbox_inches="tight", pad_inches=0.03)
    else:
        fig.savefig(output, facecolor="white")
    plt.close(fig)
    print(
        f"OK {model_tag}: PC1 {100 * evr[0]:.1f}%, "
        f"PC2 {100 * evr[1]:.1f}% -> {output}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True, help='"tag:family,scale" entries')
    p.add_argument("--variant", default="instruct")
    p.add_argument("--languages", default="en,zh,ko,ja,fr,de,pt,es,ar,it,nl,sw,yo,ps")
    p.add_argument("--emotions", default="core20")
    p.add_argument("--center-by-language", action="store_true")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--output-dir", default="figures")
    p.add_argument("--compact", action="store_true",
                   help="print-size raw figure for Figure 2 panel (b), fonts in page points; also writes a .png")
    args = p.parse_args()

    geo = load_module(GEOMETRY, "cross_language_geometry")
    rep = load_module(REPORT, "plot_full_probe_transfer_reports")
    colors = {**rep.LANGUAGE_COLORS, **EXTRA_COLORS}
    missing = [l for l in args.languages.split(",") if l.strip() and l.strip() not in colors]
    if missing:
        raise SystemExit(f"No colour defined for: {missing}")

    for spec in args.models:
        _tag, family, scale = parse_model_spec(spec)
        plot_one(geo, colors, family, scale, args)


if __name__ == "__main__":
    main()
