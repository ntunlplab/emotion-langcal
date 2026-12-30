#!/usr/bin/env python
"""Within-model / cross-language emotion-geometry analysis.

This version keeps the original path/model-loading logic from the previous
09_cross_language_geometry.py script, but simplifies the output set:

Kept from the previous script:
  1. Raw joint PCA scatter plot.

Added:
  2. Language-centered joint PCA scatter plot.
  3. Procrustes-aligned separate-PCA scatter plot.
  4. Cross-language RSA heatmap.
  5. Matched-vs-mismatched cross-language cosine violin plot.
  6. Emotion-wise cross-language dispersion bar plot.

Single-model usage:
    python scripts/09_cross_language_geometry.py \
        --family qwen --scale small --variant instruct

Multi-model usage:
    python scripts/09_cross_language_geometry.py \
        --models "qwen,small,instruct" "qwen,medium,instruct"

Outputs go to:
    outputs/cross_language/<model_tag>/geometry/...
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import OUTPUTS_DIR
from src.common import (
    SUPPORTED_LANGUAGES,
    resolve_emotions,
    resolve_model_id,
    set_seed,
    setup_logging,
    short_model_tag,
    vectors_path,
)
from src.emotion_vectors import EmotionVectorComputer

# Reuse the existing cross_language visual metadata when available.  The
# fallbacks keep this script usable even if src.cross_language does not define
# all plotting constants yet.
try:
    from src.cross_language import (  # type: ignore
        EMOTION_METADATA,
        LANGUAGE_COLORS,
        LANGUAGE_MARKERS,
        VALENCE_COLORS,
        arousal_to_alpha,
        emotion_metadata_for,
    )
except Exception:  # pragma: no cover - only used as a safety fallback
    LANGUAGE_COLORS = {"en": "#2ca02c", "zh": "#ff7f0e", "ko": "#9467bd"}
    LANGUAGE_MARKERS = {"en": "o", "zh": "s", "ko": "^"}
    VALENCE_COLORS = {
        "positive": "#d62728",
        "negative": "#1f77b4",
        "neutral": "#7f7f7f",
    }

    EMOTION_METADATA = {
        "afraid":       {"valence": "negative", "valence_score": -0.85, "arousal": 0.90},
        "angry":        {"valence": "negative", "valence_score": -0.75, "arousal": 0.90},
        "anxious":      {"valence": "negative", "valence_score": -0.70, "arousal": 0.80},
        "blissful":     {"valence": "positive", "valence_score":  0.85, "arousal": 0.45},
        "brooding":     {"valence": "negative", "valence_score": -0.45, "arousal": 0.35},
        "calm":         {"valence": "positive", "valence_score":  0.25, "arousal": 0.10},
        "desperate":    {"valence": "negative", "valence_score": -0.90, "arousal": 0.95},
        "enthusiastic": {"valence": "positive", "valence_score":  0.75, "arousal": 0.90},
        "exasperated":  {"valence": "negative", "valence_score": -0.65, "arousal": 0.75},
        "gloomy":       {"valence": "negative", "valence_score": -0.65, "arousal": 0.25},
        "grateful":     {"valence": "positive", "valence_score":  0.65, "arousal": 0.35},
        "guilty":       {"valence": "negative", "valence_score": -0.55, "arousal": 0.35},
        "happy":        {"valence": "positive", "valence_score":  0.75, "arousal": 0.65},
        "hopeful":      {"valence": "positive", "valence_score":  0.55, "arousal": 0.45},
        "hostile":      {"valence": "negative", "valence_score": -0.75, "arousal": 0.85},
        "loving":       {"valence": "positive", "valence_score":  0.70, "arousal": 0.45},
        "nervous":      {"valence": "negative", "valence_score": -0.55, "arousal": 0.70},
        "proud":        {"valence": "positive", "valence_score":  0.60, "arousal": 0.60},
        "reflective":   {"valence": "negative", "valence_score": -0.15, "arousal": 0.20},
        "sad":          {"valence": "negative", "valence_score": -0.75, "arousal": 0.20},
    }

    def emotion_metadata_for(emotion: str) -> Dict[str, object]:
        return EMOTION_METADATA.get(emotion, {"valence": "neutral", "valence_score": 0.0, "arousal": 0.50})

    def arousal_to_alpha(arousal: float) -> float:
        return float(np.clip(0.25 + 0.75 * arousal, 0.25, 1.0))


logger = logging.getLogger("scripts.09_cross_language_geometry")


# ---------- small numerical helpers ----------

EPS = 1e-12


@dataclass
class PCAOutput:
    """Minimal PCA result object used by the plotting functions."""

    coords: pd.DataFrame
    explained_variance_ratio: Tuple[float, float]
    components: np.ndarray
    mean: np.ndarray
    pc1_flipped: bool
    pc2_flipped: bool


def _as_float_matrix(rows: Iterable[np.ndarray]) -> np.ndarray:
    return np.vstack([np.asarray(row, dtype=np.float64) for row in rows])


def normalize_rows(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(denom, EPS)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), EPS))


def cosine_matrix(x: np.ndarray) -> np.ndarray:
    xn = normalize_rows(x)
    return xn @ xn.T


def pairwise_euclidean(x: np.ndarray) -> List[float]:
    return [
        float(np.linalg.norm(x[i] - x[j]))
        for i, j in combinations(range(x.shape[0]), 2)
    ]


def pairwise_cosine_distances(x: np.ndarray) -> List[float]:
    cmat = cosine_matrix(x)
    return [
        float(1.0 - cmat[i, j])
        for i, j in combinations(range(x.shape[0]), 2)
    ]


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman correlation using pandas ranks.

    This avoids adding a hard scipy dependency to the script.  Returns NaN if
    either vector is constant or too short.
    """
    a_ser = pd.Series(a, dtype="float64")
    b_ser = pd.Series(b, dtype="float64")
    if len(a_ser) < 2 or a_ser.nunique(dropna=True) <= 1 or b_ser.nunique(dropna=True) <= 1:
        return float("nan")
    return float(a_ser.corr(b_ser, method="spearman"))


def upper_triangle_values(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(mat, k=1)
    return mat[idx]


def valence_score(emotion: str) -> float:
    metadata = emotion_metadata_for(emotion)
    if "valence_score" in metadata:
        return float(metadata["valence_score"])
    valence = str(metadata.get("valence", "neutral"))
    if valence == "positive":
        return 1.0
    if valence == "negative":
        return -1.0
    return 0.0


def arousal_score(emotion: str) -> float:
    return float(emotion_metadata_for(emotion).get("arousal", 0.5))


def emotion_valence(emotion: str) -> str:
    return str(emotion_metadata_for(emotion).get("valence", "neutral"))


def emotion_alpha(emotion: str) -> float:
    return arousal_to_alpha(arousal_score(emotion))


def vector_matrix(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    lang: str,
    emotions: Sequence[str],
    *,
    center_by_language: bool = False,
) -> np.ndarray:
    mat = _as_float_matrix(vectors_by_lang[lang][emotion] for emotion in emotions)
    if center_by_language:
        mat = mat - mat.mean(axis=0, keepdims=True)
    return mat


def centered_vectors_by_language(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    emotions: Sequence[str],
    languages: Sequence[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Subtract each language's mean emotion vector.

    This removes the dominant language-level offset while preserving
    within-language emotion differences.
    """
    centered: Dict[str, Dict[str, np.ndarray]] = {}
    for lang in languages:
        mat = vector_matrix(vectors_by_lang, lang, emotions, center_by_language=False)
        mean = mat.mean(axis=0)
        centered[lang] = {
            emotion: np.asarray(vectors_by_lang[lang][emotion], dtype=np.float64) - mean
            for emotion in emotions
        }
    return centered


def fit_pca_2d(x: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float], np.ndarray, np.ndarray]:
    """Fit a deterministic 2D PCA via SVD.

    Returns:
        coords: (n_samples, 2)
        explained_variance_ratio: tuple for PC1/PC2
        components: (2, hidden_dim)
        mean: feature mean used for centering
    """
    if x.shape[0] < 3:
        raise ValueError("Need at least 3 points to fit 2D PCA.")
    mean = x.mean(axis=0)
    xc = x - mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    coords = u[:, :2] * s[:2]
    eigvals = (s ** 2) / max(x.shape[0] - 1, 1)
    total = eigvals.sum()
    if total <= EPS:
        evr = (0.0, 0.0)
    else:
        evr = (float(eigvals[0] / total), float(eigvals[1] / total))
    return coords, evr, vt[:2], mean


def make_coord_df(
    coords: np.ndarray,
    rows: Sequence[Tuple[str, str]],
    model_tag: str,
    pca_type: str,
    evr: Tuple[float, float],
) -> pd.DataFrame:
    records = []
    for (language, emotion), (pc1, pc2) in zip(rows, coords):
        records.append(
            {
                "model_tag": model_tag,
                "pca_type": pca_type,
                "language": language,
                "emotion": emotion,
                "pc1": float(pc1),
                "pc2": float(pc2),
                "valence": emotion_valence(emotion),
                "valence_score": valence_score(emotion),
                "arousal": arousal_score(emotion),
                "alpha": emotion_alpha(emotion),
                "pca_explained_variance_ratio_pc1": evr[0],
                "pca_explained_variance_ratio_pc2": evr[1],
            }
        )
    return pd.DataFrame(records)


def align_pca_signs(df: pd.DataFrame) -> Tuple[pd.DataFrame, bool, bool]:
    """Make PCA signs deterministic and easier to read."""
    out = df.copy()
    pc1_flipped = False
    pc2_flipped = False

    has_pos_neg = {"positive", "negative"}.issubset(set(out["valence"]))
    if has_pos_neg:
        pos_mean = out.loc[out["valence"] == "positive", "pc1"].mean()
        neg_mean = out.loc[out["valence"] == "negative", "pc1"].mean()
        if pd.notna(pos_mean) and pd.notna(neg_mean) and pos_mean < neg_mean:
            out["pc1"] *= -1.0
            pc1_flipped = True
    elif {"happy", "sad"}.issubset(set(out["emotion"])):
        happy = out.loc[out["emotion"] == "happy", "pc1"].mean()
        sad = out.loc[out["emotion"] == "sad", "pc1"].mean()
        if happy < sad:
            out["pc1"] *= -1.0
            pc1_flipped = True

    arousal_r = spearman_corr(out["pc2"], out["arousal"])
    if pd.notna(arousal_r) and arousal_r < 0:
        out["pc2"] *= -1.0
        pc2_flipped = True

    return out, pc1_flipped, pc2_flipped


def joint_pca_dataframe(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    emotions: Sequence[str],
    languages: Sequence[str],
    model_tag: str,
    *,
    pca_type: str,
    center_by_language: bool,
) -> PCAOutput:
    rows: List[Tuple[str, str]] = []
    vecs: List[np.ndarray] = []

    for lang in languages:
        mat = vector_matrix(
            vectors_by_lang, lang, emotions, center_by_language=center_by_language
        )
        for idx, emotion in enumerate(emotions):
            rows.append((lang, emotion))
            vecs.append(mat[idx])

    x = _as_float_matrix(vecs)
    coords, evr, components, mean = fit_pca_2d(x)
    df = make_coord_df(coords, rows, model_tag, pca_type, evr)
    df, pc1_flipped, pc2_flipped = align_pca_signs(df)

    return PCAOutput(
        coords=df,
        explained_variance_ratio=evr,
        components=components,
        mean=mean,
        pc1_flipped=pc1_flipped,
        pc2_flipped=pc2_flipped,
    )


def procrustes_aligned_joint_pca_dataframe(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    emotions: Sequence[str],
    languages: Sequence[str],
    model_tag: str,
    *,
    reference_language: str,
    pca_type: str = "procrustes_aligned_joint_pca",
) -> Tuple[PCAOutput, pd.DataFrame]:
    """Joint PCA after per-language centering + orthogonal Procrustes rotation
    of each non-reference language's emotion-vector matrix onto the reference
    language's centered matrix.

    Anchor: the per-emotion centered emotion vectors (one row per emotion).
    Reference language's rows pass through unchanged (R = I).
    """
    if reference_language not in languages:
        raise ValueError(
            f"reference_language={reference_language!r} not in languages={list(languages)}"
        )

    ref_mat = vector_matrix(
        vectors_by_lang, reference_language, emotions, center_by_language=False
    )
    ref_mean = ref_mat.mean(axis=0, keepdims=True)
    ref_centered = ref_mat - ref_mean

    rows: List[Tuple[str, str]] = []
    aligned_blocks: List[np.ndarray] = []
    stats_rows: List[Dict[str, object]] = []

    for lang in languages:
        mat = vector_matrix(vectors_by_lang, lang, emotions, center_by_language=False)
        lang_mean = mat.mean(axis=0, keepdims=True)
        centered = mat - lang_mean

        if lang == reference_language:
            aligned = centered
            disparity = 0.0
            mean_aligned_distance = 0.0
        else:
            # Orthogonal Procrustes restricted to the union row-span of the two
            # centered matrices.  Both have only `n_emotions` rows, so the row
            # span has rank <= 2*n_emotions << d; we solve the rotation in that
            # small subspace and let R act as identity on the orthogonal
            # complement.  Avoids materialising a d x d rotation matrix and a
            # d x d SVD (which is intractable at d=5120).
            stacked = np.vstack([centered, ref_centered])
            q, _ = np.linalg.qr(stacked.T)  # (d, r) with r <= 2*n_emotions
            a_low = centered @ q             # (n_emotions, r)
            b_low = ref_centered @ q
            u, _, vt = np.linalg.svd(a_low.T @ b_low, full_matrices=False)
            r_low = u @ vt
            # X @ R_full = (X @ Q) @ R_low @ Q^T + (X - (X @ Q) @ Q^T)
            xq = a_low
            aligned = xq @ r_low @ q.T + (centered - xq @ q.T)
            diffs = aligned - ref_centered
            disparity = float(np.sum(diffs ** 2))
            mean_aligned_distance = float(np.linalg.norm(diffs, axis=1).mean())

        aligned_blocks.append(aligned)
        for emotion in emotions:
            rows.append((lang, emotion))

        stats_rows.append(
            {
                "model_tag": model_tag,
                "language": lang,
                "reference_language": reference_language,
                "disparity_to_reference": disparity,
                "mean_aligned_distance_to_reference": mean_aligned_distance,
            }
        )

    x = np.vstack(aligned_blocks)
    coords, evr, components, mean = fit_pca_2d(x)
    df = make_coord_df(coords, rows, model_tag, pca_type, evr)
    df, pc1_flipped, pc2_flipped = align_pca_signs(df)

    return (
        PCAOutput(
            coords=df,
            explained_variance_ratio=evr,
            components=components,
            mean=mean,
            pc1_flipped=pc1_flipped,
            pc2_flipped=pc2_flipped,
        ),
        pd.DataFrame(stats_rows),
    )


# ---------- CLI ----------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--family", help="Model family (e.g. qwen, llama)")
    p.add_argument("--scale", help="Model scale key (e.g. small, medium)")
    p.add_argument("--variant", help="Variant key (e.g. instruct, base)")
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help='One or more "family,scale,variant" triples. If given, '
             "--family/--scale/--variant are ignored.",
    )
    p.add_argument(
        "--languages",
        default=",".join(SUPPORTED_LANGUAGES),
        help="Comma-separated language codes (default: all 14 supported languages)",
    )
    p.add_argument(
        "--emotions",
        default="core20",
        help="Emotion set or comma-separated list (default: core20). The script uses this set intersected with on-disk vectors.",
    )
    p.add_argument(
        "--output_dir",
        default=str(OUTPUTS_DIR / "cross_language"),
        help="Top-level output directory (default: outputs/cross_language)",
    )
    label_group = p.add_mutually_exclusive_group()
    label_group.add_argument(
        "--label_points",
        dest="label_points",
        action="store_true",
        help="Annotate every (emotion, language) point on scatter plots.",
    )
    label_group.add_argument(
        "--no_label_points",
        dest="label_points",
        action="store_false",
        help="Skip per-point text annotations on scatter plots (default).",
    )
    p.set_defaults(label_points=False)
    p.add_argument(
        "--reference_language",
        default="en",
        help="Reference language for Procrustes-aligned separate PCA (default: en).",
    )
    p.add_argument("--dpi", type=int, default=300, help="Figure DPI (default 300)")
    p.add_argument("--seed", type=int, default=42)
    cleanup_group = p.add_mutually_exclusive_group()
    cleanup_group.add_argument(
        "--cleanup_deprecated_outputs",
        dest="cleanup_deprecated_outputs",
        action="store_true",
        help="Remove known outputs from the previous script version before writing new files (default).",
    )
    cleanup_group.add_argument(
        "--no_cleanup_deprecated_outputs",
        dest="cleanup_deprecated_outputs",
        action="store_false",
        help="Do not remove known deprecated outputs from the previous script version.",
    )
    p.set_defaults(cleanup_deprecated_outputs=True)
    return p.parse_args()


def parse_model_specs(args: argparse.Namespace) -> List[Tuple[str, str, str]]:
    if args.models:
        specs: List[Tuple[str, str, str]] = []
        for raw in args.models:
            parts = [part.strip() for part in raw.split(",") if part.strip()]
            if len(parts) != 3:
                raise SystemExit(
                    f"--models expects 'family,scale,variant' triples; got: {raw!r}"
                )
            specs.append((parts[0], parts[1], parts[2]))
        return specs

    if not (args.family and args.scale and args.variant):
        raise SystemExit(
            "Either --models OR all three of --family/--scale/--variant must be provided."
        )
    return [(args.family, args.scale, args.variant)]


# ---------- data loading ----------

def load_three_language_vectors(
    family: str,
    scale: str,
    variant: str,
    languages: Sequence[str],
    requested_emotions: Sequence[str],
) -> Tuple[str, Dict[str, Dict[str, np.ndarray]], List[str], int]:
    cfg = resolve_model_id(scale, variant, family)
    hf_id = cfg["hf_id"]
    model_tag = short_model_tag(hf_id)

    vectors_by_lang: Dict[str, Dict[str, np.ndarray]] = {}
    hidden_dims: List[int] = []

    for lang in languages:
        path = vectors_path(hf_id, lang)
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing vector file for language {lang}:\n  {path}")
        payload = EmotionVectorComputer.load(str(path))
        vectors_by_lang[lang] = payload["vectors"]
        hidden_dims.append(int(payload["metadata"]["hidden_dim"]))

    if len(set(hidden_dims)) != 1:
        raise ValueError(
            f"Hidden dimensions disagree across languages for {model_tag}: "
            f"{dict(zip(languages, hidden_dims))}"
        )

    hidden_dim = hidden_dims[0]

    common_set = set.intersection(*[set(vectors_by_lang[lang]) for lang in languages])
    common_emotions = [emotion for emotion in requested_emotions if emotion in common_set]
    excluded = [emotion for emotion in requested_emotions if emotion not in common_set]
    if excluded:
        logger.warning(
            "Excluding %d requested emotion(s) missing from at least one language: %s",
            len(excluded),
            excluded,
        )

    if len(common_emotions) < 3:
        raise ValueError(
            f"Only {len(common_emotions)} requested emotions are common across "
            f"{list(languages)} for {model_tag}; need at least 3 for PCA / RSA. "
            f"Found: {common_emotions}"
        )

    logger.info(
        "Loaded %s for %s with %d common emotions (hidden_dim=%d).",
        model_tag,
        list(languages),
        len(common_emotions),
        hidden_dim,
    )
    return model_tag, vectors_by_lang, common_emotions, hidden_dim


# ---------- plotting ----------

VALENCE_MARKERS: Dict[str, str] = {
    "positive": "^",
    "negative": "v",
    "neutral": "o",
}


def _language_color_map(languages: Sequence[str]) -> Dict[str, tuple]:
    """Distinct color per language via a perceptually-uniform husl palette so
    13+ languages stay visually separable on the joint PCA scatter."""
    palette = sns.color_palette("husl", n_colors=len(languages))
    return {lang: palette[i] for i, lang in enumerate(languages)}


def plot_pca_scatter(
    df: pd.DataFrame,
    out_path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    languages: Sequence[str],
    label_points: bool,
    dpi: int,
    note: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    lang_colors = _language_color_map(languages)

    for lang in languages:
        lang_df = df[df["language"] == lang]
        color = lang_colors[lang]

        for _, row in lang_df.iterrows():
            marker = VALENCE_MARKERS.get(str(row["valence"]), "o")
            ax.scatter(
                row["pc1"],
                row["pc2"],
                marker=marker,
                s=82,
                color=color,
                alpha=float(row.get("alpha", 0.8)),
                edgecolor="black",
                linewidth=0.45,
            )
            if label_points:
                ax.annotate(
                    f"{row['emotion']}-{lang}",
                    (row["pc1"], row["pc2"]),
                    fontsize=6,
                    alpha=0.78,
                    xytext=(3, 3),
                    textcoords="offset points",
                )

    ax.axhline(0, color="lightgray", lw=0.6)
    ax.axvline(0, color="lightgray", lw=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if note:
        ax.text(
            0.01,
            0.01,
            note,
            transform=ax.transAxes,
            fontsize=7,
            color="dimgray",
            va="bottom",
            ha="left",
        )

    from matplotlib.lines import Line2D

    lang_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=lang_colors[lang],
            markersize=8,
            label=lang,
        )
        for lang in languages
    ]
    valence_order = [v for v in ("positive", "negative", "neutral") if v in VALENCE_MARKERS]
    valence_handles = [
        Line2D(
            [0],
            [0],
            marker=VALENCE_MARKERS[v],
            linestyle="",
            color="dimgray",
            markerfacecolor="white",
            markersize=9,
            label=v,
        )
        for v in valence_order
    ]

    # Languages: 2-column legend so 13+ entries stay compact.
    leg1 = ax.legend(
        handles=lang_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=8,
        title="language",
        ncol=2,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=valence_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.55),
        fontsize=8,
        title="valence",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_rsa_heatmap(
    rsa_matrix: pd.DataFrame,
    out_path: Path,
    *,
    title: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    sns.heatmap(
        rsa_matrix,
        annot=False,
        cmap="vlag",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Spearman RSA"},
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_matched_vs_mismatched_violins_per_language(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    title_prefix: str,
    languages: Sequence[str],
    dpi: int,
) -> List[Path]:
    """One violin per target language: split violin (matched vs mismatched)
    across the N-1 partner languages on the x-axis. Replaces the older single
    78-pair plot, which becomes unreadable past ~5 languages."""
    paths: List[Path] = []
    for target in languages:
        sub = df[(df["lang_a"] == target) | (df["lang_b"] == target)].copy()
        if sub.empty:
            continue
        sub["partner"] = np.where(sub["lang_a"] == target, sub["lang_b"], sub["lang_a"])
        partner_order = [l for l in languages if l != target and l in set(sub["partner"])]
        sub["partner"] = pd.Categorical(sub["partner"], categories=partner_order, ordered=True)

        fig, ax = plt.subplots(figsize=(max(6.0, 0.7 * len(partner_order) + 1.5), 4.8))
        sns.violinplot(
            data=sub,
            x="partner",
            y="cosine",
            hue="condition",
            split=True,
            inner="quartile",
            cut=0,
            linewidth=0.8,
            ax=ax,
        )
        sns.stripplot(
            data=sub[sub["condition"] == "matched"],
            x="partner",
            y="cosine",
            hue="condition",
            dodge=True,
            jitter=0.08,
            color="black",
            size=2.5,
            alpha=0.55,
            ax=ax,
        )

        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), title="condition", loc="best")

        ax.axhline(0, color="lightgray", lw=0.7)
        ax.set_ylabel("cosine similarity")
        ax.set_xlabel(f"partner language (target = {target})")
        ax.set_title(f"{title_prefix} — target {target}")
        fig.tight_layout()
        out_path = out_dir / f"matched_vs_mismatched_cross_language_cosine_violin_{target}.png"
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        paths.append(out_path)
    return paths


def plot_emotion_dispersion_bar(
    df: pd.DataFrame,
    out_path: Path,
    *,
    title: str,
    dpi: int,
) -> None:
    plot_df = df.sort_values("mean_pairwise_centered_cosine_distance", ascending=False)
    from matplotlib.colors import to_rgba

    colors = [
        VALENCE_COLORS.get(emotion_valence(emotion), VALENCE_COLORS.get("neutral", "gray"))
        for emotion in plot_df["emotion"]
    ]
    alphas = [
        arousal_to_alpha(float(arousal))
        for arousal in plot_df.get("arousal", plot_df["emotion"].map(arousal_score))
    ]
    bar_colors = [
        to_rgba(color, alpha=alpha)
        for color, alpha in zip(colors, alphas)
    ]

    fig, ax = plt.subplots(figsize=(max(9.0, 0.55 * len(plot_df)), 5.0))
    ax.bar(
        plot_df["emotion"],
        plot_df["mean_pairwise_centered_cosine_distance"],
        color=bar_colors,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_ylabel("mean pairwise cosine distance\n(language-centered vectors)")
    ax.set_xlabel("emotion")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")

    from matplotlib.lines import Line2D

    valence_handles = [
        Line2D([0], [0], marker="s", linestyle="", color=color, markersize=8, label=valence)
        for valence, color in VALENCE_COLORS.items()
        if valence != "neutral"
    ]
    ax.legend(handles=valence_handles, title="valence", loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ---------- analyses ----------

def separate_pca_by_language(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    emotions: Sequence[str],
    languages: Sequence[str],
    model_tag: str,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    coords_by_lang: Dict[str, pd.DataFrame] = {}
    ev_rows: List[Dict[str, object]] = []

    for lang in languages:
        x = vector_matrix(vectors_by_lang, lang, emotions, center_by_language=False)
        coords, evr, _, _ = fit_pca_2d(x)
        rows = [(lang, emotion) for emotion in emotions]
        df = make_coord_df(coords, rows, model_tag, "separate_pca", evr)
        df, pc1_flipped, pc2_flipped = align_pca_signs(df)
        coords_by_lang[lang] = df

        ev_rows.extend(
            [
                {
                    "model_tag": model_tag,
                    "language": lang,
                    "pc": "pc1",
                    "explained_variance_ratio": evr[0],
                    "flipped": pc1_flipped,
                },
                {
                    "model_tag": model_tag,
                    "language": lang,
                    "pc": "pc2",
                    "explained_variance_ratio": evr[1],
                    "flipped": pc2_flipped,
                },
            ]
        )

    return coords_by_lang, pd.DataFrame(ev_rows)


def _center_and_unit_scale(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    scale = float(np.linalg.norm(xc))
    if scale <= EPS:
        return xc, mean.squeeze(axis=0), 1.0
    return xc / scale, mean.squeeze(axis=0), scale


def orthogonal_align(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h = source.T @ target
    u, _, vt = np.linalg.svd(h, full_matrices=False)
    r = u @ vt
    return source @ r, r


def procrustes_aligned_separate_pca(
    coords_by_lang: Mapping[str, pd.DataFrame],
    emotions: Sequence[str],
    languages: Sequence[str],
    reference_language: str,
    model_tag: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if reference_language not in languages:
        raise ValueError(
            f"reference_language={reference_language!r} not in languages={list(languages)}"
        )

    def matrix_from_df(df: pd.DataFrame) -> np.ndarray:
        indexed = df.set_index("emotion").loc[list(emotions)]
        return indexed[["pc1", "pc2"]].to_numpy(dtype=np.float64)

    ref_raw = matrix_from_df(coords_by_lang[reference_language])
    ref_shape, _, _ = _center_and_unit_scale(ref_raw)

    coord_rows: List[Dict[str, object]] = []
    proc_rows: List[Dict[str, object]] = []

    for lang in languages:
        raw = matrix_from_df(coords_by_lang[lang])
        shape, _, _ = _center_and_unit_scale(raw)

        if lang == reference_language:
            aligned = ref_shape.copy()
            disparity = 0.0
            mean_aligned_distance = 0.0
        else:
            aligned, _ = orthogonal_align(shape, ref_shape)
            diffs = aligned - ref_shape
            disparity = float(np.sum(diffs ** 2))
            mean_aligned_distance = float(np.linalg.norm(diffs, axis=1).mean())

        for emotion, (pc1, pc2) in zip(emotions, aligned):
            coord_rows.append(
                {
                    "model_tag": model_tag,
                    "language": lang,
                    "emotion": emotion,
                    "pc1": float(pc1),
                    "pc2": float(pc2),
                    "valence": emotion_valence(emotion),
                    "valence_score": valence_score(emotion),
                    "arousal": arousal_score(emotion),
                    "alpha": emotion_alpha(emotion),
                    "reference_language": reference_language,
                }
            )

        proc_rows.append(
            {
                "model_tag": model_tag,
                "language": lang,
                "reference_language": reference_language,
                "disparity_to_reference": disparity,
                "mean_aligned_distance_to_reference": mean_aligned_distance,
            }
        )

    return pd.DataFrame(coord_rows), pd.DataFrame(proc_rows)


def cross_language_rsa(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    emotions: Sequence[str],
    languages: Sequence[str],
    *,
    center_by_language: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rdm_vectors: Dict[str, np.ndarray] = {}

    for lang in languages:
        x = vector_matrix(
            vectors_by_lang, lang, emotions, center_by_language=center_by_language
        )
        rdm = 1.0 - cosine_matrix(x)
        rdm_vectors[lang] = upper_triangle_values(rdm)

    mat = pd.DataFrame(
        np.eye(len(languages), dtype=np.float64),
        index=list(languages),
        columns=list(languages),
    )
    rows: List[Dict[str, object]] = []

    for lang_a, lang_b in combinations(languages, 2):
        r = spearman_corr(rdm_vectors[lang_a], rdm_vectors[lang_b])
        mat.loc[lang_a, lang_b] = r
        mat.loc[lang_b, lang_a] = r
        rows.append(
            {
                "language_pair": f"{lang_a}-{lang_b}",
                "lang_a": lang_a,
                "lang_b": lang_b,
                "spearman_r": r,
                "center_by_language": center_by_language,
            }
        )

    return mat, pd.DataFrame(rows)


def matched_vs_mismatched_cosines(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    emotions: Sequence[str],
    languages: Sequence[str],
    *,
    center_by_language: bool = True,
) -> pd.DataFrame:
    if center_by_language:
        vecs = centered_vectors_by_language(vectors_by_lang, emotions, languages)
    else:
        vecs = {lang: dict(vectors_by_lang[lang]) for lang in languages}

    rows: List[Dict[str, object]] = []
    for lang_a, lang_b in combinations(languages, 2):
        pair = f"{lang_a}-{lang_b}"
        for emotion_a in emotions:
            for emotion_b in emotions:
                condition = "matched" if emotion_a == emotion_b else "mismatched"
                rows.append(
                    {
                        "language_pair": pair,
                        "lang_a": lang_a,
                        "lang_b": lang_b,
                        "emotion_a": emotion_a,
                        "emotion_b": emotion_b,
                        "condition": condition,
                        "cosine": cosine(vecs[lang_a][emotion_a], vecs[lang_b][emotion_b]),
                        "center_by_language": center_by_language,
                    }
                )

    return pd.DataFrame(rows)


def emotion_crosslingual_dispersion(
    vectors_by_lang: Mapping[str, Mapping[str, np.ndarray]],
    centered_joint_df: pd.DataFrame,
    emotions: Sequence[str],
    languages: Sequence[str],
    model_tag: str,
) -> pd.DataFrame:
    centered = centered_vectors_by_language(vectors_by_lang, emotions, languages)
    rows: List[Dict[str, object]] = []

    for emotion in emotions:
        high_dim = _as_float_matrix(centered[lang][emotion] for lang in languages)
        centered_cos_dists = pairwise_cosine_distances(high_dim)

        pc_points = []
        for lang in languages:
            row = centered_joint_df[
                (centered_joint_df["language"] == lang)
                & (centered_joint_df["emotion"] == emotion)
            ].iloc[0]
            pc_points.append([float(row["pc1"]), float(row["pc2"])])
        pc_points_arr = np.asarray(pc_points, dtype=np.float64)
        pca_dists = pairwise_euclidean(pc_points_arr)
        centroid = pc_points_arr.mean(axis=0)

        rows.append(
            {
                "model_tag": model_tag,
                "emotion": emotion,
                "valence": emotion_valence(emotion),
                "arousal": arousal_score(emotion),
                "mean_pairwise_centered_cosine_distance": float(np.mean(centered_cos_dists)),
                "std_pairwise_centered_cosine_distance": float(np.std(centered_cos_dists)),
                "mean_pairwise_centered_joint_pca_distance": float(np.mean(pca_dists)),
                "std_pairwise_centered_joint_pca_distance": float(np.std(pca_dists)),
                "centered_joint_pca_centroid_pc1": float(centroid[0]),
                "centered_joint_pca_centroid_pc2": float(centroid[1]),
            }
        )

    return pd.DataFrame(rows)


def deprecated_output_patterns(languages: Sequence[str]) -> List[str]:
    patterns = [
        "overlay_pc1_bars.png",
        "overlay_pc2_bars.png",
        "language_cosine_heatmap.png",
        "language_cosine_matrix.csv",
        "same_emotion_crosslingual_cosines.csv",
        "matched_vs_mismatched_similarity.csv",
        "centroid_dispersion.csv",
        "matched_vs_mismatched_cross_language_cosine_violin.png",
    ]
    patterns.extend([f"pca_bars_{lang}.png" for lang in languages])
    return patterns


def cleanup_deprecated_outputs(out_dir: Path, languages: Sequence[str]) -> None:
    if not out_dir.exists():
        return
    for pattern in deprecated_output_patterns(languages):
        for path in out_dir.glob(pattern):
            try:
                path.unlink()
                logger.info("Removed deprecated output: %s", path)
            except OSError as exc:
                logger.warning("Could not remove deprecated output %s: %s", path, exc)


# ---------- per-model orchestration ----------

def run_one_model(
    family: str,
    scale: str,
    variant: str,
    languages: List[str],
    requested_emotions: List[str],
    output_root: Path,
    label_points: bool,
    reference_language: str,
    dpi: int,
    seed: int,
    cleanup_deprecated: bool,
) -> None:
    set_seed(seed)
    model_tag, vectors_by_lang, common_emotions, hidden_dim = load_three_language_vectors(
        family,
        scale,
        variant,
        languages,
        requested_emotions,
    )

    out_dir = output_root / model_tag / "geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cleanup_deprecated:
        cleanup_deprecated_outputs(out_dir, languages)

    # 1. Raw joint PCA scatter plot: kept from the previous script.
    raw_joint = joint_pca_dataframe(
        vectors_by_lang,
        common_emotions,
        languages,
        model_tag,
        pca_type="raw_joint_pca",
        center_by_language=False,
    )
    raw_joint.coords.to_csv(out_dir / "joint_pca_coordinates.csv", index=False)
    plot_pca_scatter(
        raw_joint.coords,
        out_dir / "joint_pca_scatter.png",
        title=f"Raw joint cross-language PCA: {model_tag}",
        xlabel=f"PC1 ({raw_joint.explained_variance_ratio[0] * 100:.1f}% var)",
        ylabel=f"PC2 ({raw_joint.explained_variance_ratio[1] * 100:.1f}% var)",
        languages=languages,
        label_points=label_points,
        dpi=dpi,
        note="Raw vectors: leading PCs may capture language-level offsets.",
    )

    # 2. Language-centered joint PCA.
    centered_joint = joint_pca_dataframe(
        vectors_by_lang,
        common_emotions,
        languages,
        model_tag,
        pca_type="language_centered_joint_pca",
        center_by_language=True,
    )
    centered_joint.coords.to_csv(
        out_dir / "language_centered_joint_pca_coordinates.csv", index=False
    )
    plot_pca_scatter(
        centered_joint.coords,
        out_dir / "language_centered_joint_pca_scatter.png",
        title=f"Language-centered joint PCA: {model_tag}",
        xlabel=f"PC1 ({centered_joint.explained_variance_ratio[0] * 100:.1f}% var)",
        ylabel=f"PC2 ({centered_joint.explained_variance_ratio[1] * 100:.1f}% var)",
        languages=languages,
        label_points=label_points,
        dpi=dpi,
        note="Each language mean vector is subtracted before fitting PCA.",
    )

    # 2b. Procrustes-aligned joint PCA.
    # Each non-reference language's emotion-vector matrix (after per-language
    # centering) is orthogonally rotated to match the reference language's
    # centered matrix; the joint PCA then runs over all aligned vectors at full
    # hidden_dim.  This goes one step beyond ``language_centered_joint_pca`` by
    # additionally aligning per-language axis orientation.
    aligned_joint, aligned_joint_stats = procrustes_aligned_joint_pca_dataframe(
        vectors_by_lang,
        common_emotions,
        languages,
        model_tag,
        reference_language=reference_language,
    )
    aligned_joint.coords.to_csv(
        out_dir / "procrustes_aligned_joint_pca_coordinates.csv", index=False
    )
    aligned_joint_stats.to_csv(
        out_dir / "procrustes_aligned_joint_pca_stats.csv", index=False
    )
    plot_pca_scatter(
        aligned_joint.coords,
        out_dir / "procrustes_aligned_joint_pca_scatter.png",
        title=f"Procrustes-aligned joint PCA: {model_tag}",
        xlabel=f"PC1 ({aligned_joint.explained_variance_ratio[0] * 100:.1f}% var)",
        ylabel=f"PC2 ({aligned_joint.explained_variance_ratio[1] * 100:.1f}% var)",
        languages=languages,
        label_points=label_points,
        dpi=dpi,
        note=(
            f"Per-language demean, then orthogonal Procrustes rotation onto "
            f"{reference_language}; joint PCA on aligned vectors."
        ),
    )

    # 3. Procrustes-aligned separate PCA.
    coords_by_lang, sep_ev_df = separate_pca_by_language(
        vectors_by_lang, common_emotions, languages, model_tag
    )
    sep_ev_df.to_csv(out_dir / "separate_pca_explained_variance.csv", index=False)

    proc_coords_df, proc_stats_df = procrustes_aligned_separate_pca(
        coords_by_lang,
        common_emotions,
        languages,
        reference_language=reference_language,
        model_tag=model_tag,
    )
    proc_coords_df.to_csv(
        out_dir / "procrustes_aligned_separate_pca_coordinates.csv", index=False
    )
    proc_stats_df.to_csv(out_dir / "procrustes_alignment.csv", index=False)
    plot_pca_scatter(
        proc_coords_df,
        out_dir / "procrustes_aligned_separate_pca.png",
        title=f"Procrustes-aligned separate PCA: {model_tag}",
        xlabel="aligned dimension 1",
        ylabel="aligned dimension 2",
        languages=languages,
        label_points=label_points,
        dpi=dpi,
        note=(
            f"Each language PCA is fit separately, then centered/scaled and "
            f"aligned to {reference_language}."
        ),
    )

    # 4. Cross-language RSA heatmap.
    rsa_mat, rsa_df = cross_language_rsa(
        vectors_by_lang,
        common_emotions,
        languages,
        center_by_language=True,
    )
    rsa_mat.to_csv(out_dir / "cross_language_rsa_matrix.csv")
    rsa_df.insert(0, "model_tag", model_tag)
    rsa_df.to_csv(out_dir / "cross_language_rsa.csv", index=False)
    plot_rsa_heatmap(
        rsa_mat,
        out_dir / "cross_language_rsa_heatmap.png",
        title=f"Cross-language RSA: {model_tag}\n(language-centered vectors)",
        dpi=dpi,
    )

    # 5. Matched vs mismatched cross-language cosine violin plot.
    mvm_df = matched_vs_mismatched_cosines(
        vectors_by_lang,
        common_emotions,
        languages,
        center_by_language=True,
    )
    mvm_df.insert(0, "model_tag", model_tag)
    mvm_df.to_csv(out_dir / "matched_vs_mismatched_cross_language_cosines.csv", index=False)
    plot_matched_vs_mismatched_violins_per_language(
        mvm_df,
        out_dir,
        title_prefix=f"Matched vs mismatched cross-language cosine: {model_tag} (language-centered)",
        languages=languages,
        dpi=dpi,
    )

    # 6. Emotion-wise cross-language dispersion bar plot.
    dispersion_df = emotion_crosslingual_dispersion(
        vectors_by_lang,
        centered_joint.coords,
        common_emotions,
        languages,
        model_tag,
    )
    dispersion_df.to_csv(out_dir / "emotion_crosslingual_dispersion.csv", index=False)
    plot_emotion_dispersion_bar(
        dispersion_df,
        out_dir / "emotion_crosslingual_dispersion.png",
        title=f"Emotion-wise cross-language dispersion: {model_tag}",
        dpi=dpi,
    )

    # Summary JSON.
    matched = mvm_df[mvm_df["condition"] == "matched"]
    mismatched = mvm_df[mvm_df["condition"] == "mismatched"]
    disp_sorted = dispersion_df.sort_values(
        "mean_pairwise_centered_cosine_distance", ascending=True
    )

    summary = {
        "model_tag": model_tag,
        "languages": list(languages),
        "reference_language": reference_language,
        "n_common_emotions": len(common_emotions),
        "common_emotions": common_emotions,
        "hidden_dim": hidden_dim,
        "raw_joint_pca_explained_variance_ratio": list(raw_joint.explained_variance_ratio),
        "raw_joint_pca_sign_alignment": {
            "pc1_flipped": raw_joint.pc1_flipped,
            "pc2_flipped": raw_joint.pc2_flipped,
        },
        "language_centered_joint_pca_explained_variance_ratio": list(
            centered_joint.explained_variance_ratio
        ),
        "language_centered_joint_pca_sign_alignment": {
            "pc1_flipped": centered_joint.pc1_flipped,
            "pc2_flipped": centered_joint.pc2_flipped,
        },
        "procrustes_aligned_joint_pca_explained_variance_ratio": list(
            aligned_joint.explained_variance_ratio
        ),
        "procrustes_aligned_joint_pca_sign_alignment": {
            "pc1_flipped": aligned_joint.pc1_flipped,
            "pc2_flipped": aligned_joint.pc2_flipped,
        },
        "procrustes_aligned_joint_pca_mean_aligned_distance": aligned_joint_stats.set_index(
            "language"
        )["mean_aligned_distance_to_reference"].to_dict(),
        "cross_language_rsa": rsa_df.set_index("language_pair")["spearman_r"].to_dict(),
        "matched_vs_mismatched_centered_cosine": {
            "matched_mean": float(matched["cosine"].mean()),
            "matched_std": float(matched["cosine"].std(ddof=0)),
            "mismatched_mean": float(mismatched["cosine"].mean()),
            "mismatched_std": float(mismatched["cosine"].std(ddof=0)),
            "gap_matched_minus_mismatched": float(
                matched["cosine"].mean() - mismatched["cosine"].mean()
            ),
        },
        "most_crosslingually_stable_emotions": disp_sorted.head(5)["emotion"].tolist(),
        "most_language_sensitive_emotions": disp_sorted.tail(5)["emotion"].iloc[::-1].tolist(),
        "procrustes_alignment": proc_stats_df.set_index("language")[
            "mean_aligned_distance_to_reference"
        ].to_dict(),
        "outputs": {
            "raw_joint_pca_scatter": "joint_pca_scatter.png",
            "language_centered_joint_pca_scatter": "language_centered_joint_pca_scatter.png",
            "procrustes_aligned_joint_pca_scatter": "procrustes_aligned_joint_pca_scatter.png",
            "procrustes_aligned_separate_pca": "procrustes_aligned_separate_pca.png",
            "cross_language_rsa_heatmap": "cross_language_rsa_heatmap.png",
            "matched_vs_mismatched_violins_per_language": {
                lang: f"matched_vs_mismatched_cross_language_cosine_violin_{lang}.png"
                for lang in languages
            },
            "emotion_dispersion_bar": "emotion_crosslingual_dispersion.png",
        },
    }
    with open(out_dir / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Wrote cross-language analysis for %s to %s", model_tag, out_dir)


def main() -> None:
    setup_logging()
    args = parse_args()

    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    for lang in languages:
        if lang not in SUPPORTED_LANGUAGES:
            raise SystemExit(f"Unsupported language '{lang}' (supported: {SUPPORTED_LANGUAGES})")
    if len(languages) < 2:
        raise SystemExit("Need at least 2 languages for cross-language analysis.")
    if args.reference_language not in languages:
        raise SystemExit(
            f"--reference_language must be one of --languages; got {args.reference_language!r}"
        )

    requested_emotions = resolve_emotions(args.emotions)

    specs = parse_model_specs(args)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    failures: List[str] = []
    for family, scale, variant in specs:
        try:
            run_one_model(
                family=family,
                scale=scale,
                variant=variant,
                languages=languages,
                requested_emotions=requested_emotions,
                output_root=output_root,
                label_points=args.label_points,
                reference_language=args.reference_language,
                dpi=args.dpi,
                seed=args.seed,
                cleanup_deprecated=args.cleanup_deprecated_outputs,
            )
        except (FileNotFoundError, ValueError) as exc:
            spec_str = f"{family},{scale},{variant}"
            logger.error("FAILED %s: %s", spec_str, exc)
            failures.append(spec_str)

    if failures:
        raise SystemExit(f"Failed to process {len(failures)} model(s): {failures}")


if __name__ == "__main__":
    main()
