"""Cross-language emotion-geometry analysis helpers.

This module powers `scripts/09_cross_language_geometry.py`. It is concerned with
**within-model / cross-language** comparisons: for a single model, do its
emotion vectors across configured languages share a common geometry?

Nothing here is cross-model — that lives in `cross_scale.py`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from .emotion_metadata import EMOTION_METADATA

logger = logging.getLogger(__name__)


# ---------- emotion metadata ----------

VALENCE_COLORS = {"positive": "#d62728", "negative": "#1f77b4", "neutral": "#7f7f7f"}
LANGUAGE_COLORS = {"en": "#2ca02c", "zh": "#ff7f0e", "ko": "#9467bd"}
LANGUAGE_MARKERS = {"en": "o", "zh": "s", "ko": "^"}


def emotion_metadata_for(emotion: str) -> Dict[str, object]:
    """Return {valence, arousal} for an emotion, falling back to neutral / 0.5."""
    if emotion in EMOTION_METADATA:
        return EMOTION_METADATA[emotion]
    logger.warning("No metadata for emotion '%s'; using valence=neutral, arousal=0.5", emotion)
    return {"valence": "neutral", "valence_score": 0.0, "arousal": 0.50}


def arousal_to_alpha(arousal: float) -> float:
    """Map arousal in [0, 1] to alpha in [0.25, 1.0]."""
    a = max(0.0, min(1.0, float(arousal)))
    return 0.25 + 0.75 * a


# ---------- common-emotion ordering ----------

VALENCE_SORT_ORDER = {"positive": 0, "neutral": 1, "negative": 2}


def order_emotions_by_valence(emotions: Sequence[str]) -> List[str]:
    """Sort by (valence-bucket, alphabetical) using EMOTION_METADATA.

    Used for bar-plot ordering. Keeps the same ordering across all three
    languages so per-language bar plots are directly comparable.
    """
    def key(e: str) -> Tuple[int, str]:
        meta = emotion_metadata_for(e)
        return (VALENCE_SORT_ORDER.get(str(meta["valence"]), 1), e)
    return sorted(emotions, key=key)


# ---------- joint PCA + sign alignment ----------

@dataclass
class JointPCAResult:
    pc1: Dict[str, Dict[str, float]]      # pc1[lang][emotion]
    pc2: Dict[str, Dict[str, float]]      # pc2[lang][emotion]
    explained_variance_ratio: Tuple[float, float]
    pc1_flipped: bool
    pc2_flipped: bool


def joint_cross_language_pca(
    vectors_by_lang: Dict[str, Dict[str, np.ndarray]],
    common_emotions: List[str],
) -> JointPCAResult:
    """Stack all (lang, emotion) vectors and fit a single PCA.

    Per the spec: PCA is fit ONCE on the union of vectors so that PC1/PC2
    coordinates are directly comparable across languages. Per-language PCA
    fits would yield non-comparable axes.
    """
    languages = list(vectors_by_lang.keys())

    rows: List[np.ndarray] = []
    row_keys: List[Tuple[str, str]] = []  # (lang, emotion)
    for lang in languages:
        for emotion in common_emotions:
            rows.append(vectors_by_lang[lang][emotion].astype(np.float64))
            row_keys.append((lang, emotion))
    X = np.stack(rows, axis=0)

    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X)  # (n, 2)

    pc1: Dict[str, Dict[str, float]] = {lang: {} for lang in languages}
    pc2: Dict[str, Dict[str, float]] = {lang: {} for lang in languages}
    for (lang, emotion), z in zip(row_keys, Z):
        pc1[lang][emotion] = float(z[0])
        pc2[lang][emotion] = float(z[1])

    # ---- deterministic sign alignment ----
    # Sign alignment is for visualization only; it does NOT turn PC1 / PC2 into
    # supervised valence / arousal axes. Anchor pairs only re-orient the same
    # axis so that figures are stable across re-runs.
    pc1_flipped = _maybe_flip_axis(
        pc1, languages, anchor_high="happy", anchor_low="sad",
        axis_name="PC1",
    )
    pc2_flipped = _maybe_flip_axis(
        pc2, languages, anchor_high="enthusiastic", anchor_low="calm",
        axis_name="PC2",
    )

    return JointPCAResult(
        pc1=pc1,
        pc2=pc2,
        explained_variance_ratio=(
            float(pca.explained_variance_ratio_[0]),
            float(pca.explained_variance_ratio_[1]),
        ),
        pc1_flipped=pc1_flipped,
        pc2_flipped=pc2_flipped,
    )


def _maybe_flip_axis(
    coords: Dict[str, Dict[str, float]],
    languages: Sequence[str],
    anchor_high: str,
    anchor_low: str,
    axis_name: str,
) -> bool:
    """Flip `coords` in-place if anchor_high's mean coord is below anchor_low's.

    Returns True iff a flip was applied. If either anchor is missing across all
    languages, do nothing and log it.
    """
    sample_lang = next(iter(languages))
    missing = [a for a in (anchor_high, anchor_low) if a not in coords[sample_lang]]
    if missing:
        logger.info(
            "%s sign alignment skipped: anchor(s) %s missing from common_emotions — leaving sign as-is.",
            axis_name, missing,
        )
        return False

    mean_high = np.mean([coords[lang][anchor_high] for lang in languages])
    mean_low = np.mean([coords[lang][anchor_low] for lang in languages])
    if mean_high >= mean_low:
        return False

    for lang in languages:
        for emotion in list(coords[lang].keys()):
            coords[lang][emotion] = -coords[lang][emotion]
    logger.info(
        "%s flipped so mean(%s) > mean(%s) across languages.",
        axis_name, anchor_high, anchor_low,
    )
    return True


# ---------- cosine analyses ----------

def _l2_normalize(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / (norm + eps)


def language_tagged_cosine_matrix(
    vectors_by_lang: Dict[str, Dict[str, np.ndarray]],
    common_emotions: List[str],
    languages: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Cosine similarity over labels grouped by emotion then language.

    Row/col order: emotion1_lang1, emotion1_lang2, ..., emotion2_lang1, ...
    """
    labels: List[str] = []
    rows: List[np.ndarray] = []
    for emotion in common_emotions:
        for lang in languages:
            labels.append(f"{emotion}_{lang}")
            rows.append(vectors_by_lang[lang][emotion].astype(np.float32))
    M = _l2_normalize(np.stack(rows, axis=0))
    sim = np.clip(M @ M.T, -1.0, 1.0)
    return sim, labels


def same_emotion_crosslingual_cosines(
    vectors_by_lang: Dict[str, Dict[str, np.ndarray]],
    common_emotions: List[str],
) -> List[Dict[str, float]]:
    """For each emotion, cosine(en,zh), cos(en,ko), cos(zh,ko) and summary stats."""
    rows: List[Dict[str, float]] = []
    for emotion in common_emotions:
        v_en = _l2_normalize(vectors_by_lang["en"][emotion].astype(np.float32))
        v_zh = _l2_normalize(vectors_by_lang["zh"][emotion].astype(np.float32))
        v_ko = _l2_normalize(vectors_by_lang["ko"][emotion].astype(np.float32))
        c_en_zh = float(np.dot(v_en, v_zh))
        c_en_ko = float(np.dot(v_en, v_ko))
        c_zh_ko = float(np.dot(v_zh, v_ko))
        triple = np.array([c_en_zh, c_en_ko, c_zh_ko])
        rows.append({
            "emotion": emotion,
            "cos_en_zh": c_en_zh,
            "cos_en_ko": c_en_ko,
            "cos_zh_ko": c_zh_ko,
            "mean_crosslingual_cosine": float(triple.mean()),
            "std_crosslingual_cosine": float(triple.std(ddof=0)),
        })
    return rows


def matched_vs_mismatched_similarity(
    vectors_by_lang: Dict[str, Dict[str, np.ndarray]],
    common_emotions: List[str],
    n_permutations: int = 1000,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Per language pair: matched (same-emotion) vs mismatched (different-emotion) cosines.

    Optionally adds a permutation p-value: shuffle the second language's emotion
    labels and recompute the matched mean; p = P(perm_matched_mean >= observed).
    """
    rng = np.random.default_rng(seed)
    pairs = list(combinations(["en", "zh", "ko"], 2))
    n = len(common_emotions)
    out: List[Dict[str, float]] = []

    for lang_a, lang_b in pairs:
        A = _l2_normalize(np.stack([vectors_by_lang[lang_a][e] for e in common_emotions], axis=0).astype(np.float32))
        B = _l2_normalize(np.stack([vectors_by_lang[lang_b][e] for e in common_emotions], axis=0).astype(np.float32))
        sim = np.clip(A @ B.T, -1.0, 1.0)  # (n, n)

        matched = np.diag(sim).astype(np.float64)
        off = ~np.eye(n, dtype=bool)
        mismatched = sim[off].astype(np.float64)

        observed_matched_mean = float(matched.mean())

        # Permutation test: shuffle B's emotion ordering, recompute matched mean.
        perm_means = np.empty(n_permutations, dtype=np.float64)
        for i in range(n_permutations):
            perm = rng.permutation(n)
            perm_means[i] = float(np.diag(sim[:, perm]).mean())
        p_value = float(np.mean(perm_means >= observed_matched_mean))

        out.append({
            "language_pair": f"{lang_a}-{lang_b}",
            "matched_mean": observed_matched_mean,
            "matched_std": float(matched.std(ddof=0)),
            "mismatched_mean": float(mismatched.mean()),
            "mismatched_std": float(mismatched.std(ddof=0)),
            "gap_matched_minus_mismatched": observed_matched_mean - float(mismatched.mean()),
            "n_matched": int(matched.size),
            "n_mismatched": int(mismatched.size),
            "permutation_p_value": p_value,
            "n_permutations": int(n_permutations),
        })
    return out


def cross_language_rsa(
    vectors_by_lang: Dict[str, Dict[str, np.ndarray]],
    common_emotions: List[str],
) -> List[Dict[str, float]]:
    """Spearman correlation of upper-triangular emotion-emotion RDMs across languages."""
    pairs = list(combinations(["en", "zh", "ko"], 2))
    rdms: Dict[str, np.ndarray] = {}
    for lang in ["en", "zh", "ko"]:
        V = _l2_normalize(np.stack([vectors_by_lang[lang][e] for e in common_emotions], axis=0).astype(np.float32))
        sim = np.clip(V @ V.T, -1.0, 1.0)
        rdms[lang] = 1.0 - sim

    iu = np.triu_indices(len(common_emotions), k=1)
    out: List[Dict[str, float]] = []
    for lang_a, lang_b in pairs:
        flat_a = rdms[lang_a][iu]
        flat_b = rdms[lang_b][iu]
        r, p = spearmanr(flat_a, flat_b)
        out.append({
            "language_pair": f"{lang_a}-{lang_b}",
            "spearman_r": float(r) if not np.isnan(r) else 0.0,
            "p_value": float(p) if not np.isnan(p) else 1.0,
            "n_pairs": int(flat_a.size),
        })
    return out


# ---------- centroid / dispersion in joint PCA space ----------

def centroid_dispersion(
    pca_result: JointPCAResult,
    common_emotions: List[str],
) -> List[Dict[str, float]]:
    """For each emotion, centroid in PCA 2-space and per-language distances."""
    languages = ["en", "zh", "ko"]
    rows: List[Dict[str, float]] = []
    for emotion in common_emotions:
        pts = np.array([
            [pca_result.pc1[lang][emotion], pca_result.pc2[lang][emotion]]
            for lang in languages
        ])
        centroid = pts.mean(axis=0)
        dists = np.linalg.norm(pts - centroid, axis=1)
        pairwise = [
            float(np.linalg.norm(pts[i] - pts[j]))
            for i, j in combinations(range(len(languages)), 2)
        ]
        rows.append({
            "emotion": emotion,
            "centroid_pc1": float(centroid[0]),
            "centroid_pc2": float(centroid[1]),
            "dist_en_to_centroid": float(dists[0]),
            "dist_zh_to_centroid": float(dists[1]),
            "dist_ko_to_centroid": float(dists[2]),
            "mean_pairwise_language_distance": float(np.mean(pairwise)),
        })
    return rows


# ---------- optional: Procrustes ----------

def procrustes_alignment(
    vectors_by_lang: Dict[str, Dict[str, np.ndarray]],
    common_emotions: List[str],
) -> List[Dict[str, float]]:
    """Orthogonal Procrustes alignment between language-pair vector matrices.

    Reports:
      - procrustes_error: ||A_c R - B_c||_F^2 under the optimal rotation R.
      - procrustes_similarity: 1 - err / ||B_c||_F^2. Equals 1 for a perfect
        rotation match, 0 when residual matches B's energy, and goes negative
        when even the best rotation leaves a residual larger than B itself
        (e.g. when language-pair magnitudes are very different).

    Implementation note: when n_emotions << hidden_dim, scipy's
    orthogonal_procrustes does a full d×d SVD which is dominated by the hidden
    size (e.g. 4096×4096 → many minutes). We avoid that by using thin SVDs of
    the centered matrices: the singular values of A_c^T B_c (d×d, rank ≤ n)
    equal those of an n×n matrix M = diag(s_a) U_a^T U_b diag(s_b), and the
    rotation R itself is never needed for the reported metrics.
    """
    pairs = list(combinations(["en", "zh", "ko"], 2))
    out: List[Dict[str, float]] = []
    for lang_a, lang_b in pairs:
        A = np.stack([vectors_by_lang[lang_a][e] for e in common_emotions], axis=0).astype(np.float64)
        B = np.stack([vectors_by_lang[lang_b][e] for e in common_emotions], axis=0).astype(np.float64)
        A_c = A - A.mean(axis=0, keepdims=True)
        B_c = B - B.mean(axis=0, keepdims=True)

        u_a, s_a, _ = np.linalg.svd(A_c, full_matrices=False)
        u_b, s_b, _ = np.linalg.svd(B_c, full_matrices=False)
        M = (s_a[:, None] * (u_a.T @ u_b)) * s_b[None, :]
        sum_sv = float(np.linalg.svd(M, compute_uv=False).sum())

        a_norm_sq = float((A_c ** 2).sum())
        b_norm_sq = float((B_c ** 2).sum())
        err = a_norm_sq + b_norm_sq - 2.0 * sum_sv
        # numerical floor at 0 — Procrustes residual cannot be negative
        err = max(err, 0.0)
        similarity = 1.0 - err / b_norm_sq if b_norm_sq > 0 else 0.0
        out.append({
            "language_pair": f"{lang_a}-{lang_b}",
            "procrustes_error": err,
            "procrustes_similarity": float(similarity),
            "procrustes_scale": sum_sv,
        })
    return out
