# CODE REVIEW: PASSED - 2026-04-21
# Verified: Categories 1 (hooks N/A), 2 (multi-GPU), 3 (numerical), 6 (file I/O)
"""Validation utilities: logit lens, cosine similarity, layer separation, plots."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------- numerical utilities ----------


def l2_normalize(vec: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    return vec / (norm + 1e-8)


# ---------- logit lens ----------


def logit_lens(
    emotion_vectors: Dict[str, np.ndarray],
    model,
    tokenizer,
    top_k: int = 10,
) -> Dict[str, dict]:
    """Project each emotion direction through the unembedding matrix."""
    # lm_head.weight may be sharded across GPUs under device_map="auto";
    # gather to CPU for the matmul.
    weight = model.get_output_embeddings().weight
    W = weight.detach().to("cpu", dtype=torch.float32).numpy()  # (vocab, hidden)

    results: Dict[str, dict] = {}
    for emotion, vec in emotion_vectors.items():
        v = l2_normalize(vec.astype(np.float32))
        logits = W @ v  # (vocab,)
        top_idx = np.argsort(-logits)[:top_k]
        bot_idx = np.argsort(logits)[:top_k]
        results[emotion] = {
            "top_tokens": [tokenizer.decode([int(i)]).strip() for i in top_idx],
            "top_logits": [float(logits[i]) for i in top_idx],
            "bottom_tokens": [tokenizer.decode([int(i)]).strip() for i in bot_idx],
            "bottom_logits": [float(logits[i]) for i in bot_idx],
        }
    return results


# ---------- cosine similarity ----------


def compute_cosine_similarity_matrix(
    emotion_vectors: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, List[str]]:
    emotions = list(emotion_vectors.keys())
    matrix = np.stack([emotion_vectors[e] for e in emotions], axis=0).astype(np.float32)
    matrix = l2_normalize(matrix, axis=-1)
    sim = matrix @ matrix.T
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim, emotions


# ---------- layer separation ----------


def compute_layer_separation(
    activations: np.ndarray,
    labels: List[str],
    emotions: List[str],
) -> np.ndarray:
    """Mean pairwise cosine distance between per-emotion mean vectors, per layer."""
    if activations.ndim != 3:
        raise ValueError(
            f"activations must be 3D; got shape {activations.shape}"
        )
    labels_arr = np.asarray(labels)
    n_layers = activations.shape[1]
    out = np.zeros(n_layers, dtype=np.float32)

    for layer in range(n_layers):
        means = []
        for e in emotions:
            mask = labels_arr == e
            if not mask.any():
                continue
            means.append(activations[mask, layer, :].mean(axis=0))
        if len(means) < 2:
            out[layer] = 0.0
            continue
        M = np.stack(means, axis=0).astype(np.float32)
        M = l2_normalize(M, axis=-1)
        sim = M @ M.T
        iu = np.triu_indices(M.shape[0], k=1)
        dists = 1.0 - np.abs(sim[iu])
        out[layer] = float(dists.mean())
    return out


# ---------- plotting ----------


def _short_model_id(model_id: str) -> str:
    return model_id.split("/")[-1]


def plot_all_validation(
    emotion_vectors: Dict[str, np.ndarray],
    activations: np.ndarray,
    labels: List[str],
    model_id: str,
    output_dir: str,
    logit_lens_results: Dict[str, dict] | None = None,
    valence_signs: Dict[str, int] | None = None,
    cosine_vectors: Dict[str, np.ndarray] | None = None,
    cosine_title_suffix: str | None = None,
    cosine_output_name: str = "cosine_similarity_heatmap.png",
    pca_title_suffix: str | None = None,
    pca_output_name: str = "pca_valence_arousal.png",
    logit_lens_title_suffix: str | None = None,
    logit_lens_output_name: str = "logit_lens_table.png",
) -> None:
    """Write the four validation figures for a single model."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.decomposition import PCA

    short = _short_model_id(model_id)
    fig_dir = os.path.join(output_dir, "figures", short)
    os.makedirs(fig_dir, exist_ok=True)

    emotions = list(emotion_vectors.keys())
    heatmap_vectors = cosine_vectors if cosine_vectors is not None else emotion_vectors
    sim, ordered = compute_cosine_similarity_matrix(heatmap_vectors)

    # 1. Cosine similarity clustered heatmap.
    cg = sns.clustermap(
        sim, xticklabels=ordered, yticklabels=ordered, cmap="RdBu_r",
        vmin=-1, vmax=1, figsize=(max(8, len(ordered) * 0.35), max(8, len(ordered) * 0.35)),
    )
    title = f"Cosine similarity (clustered) — {short}"
    if cosine_title_suffix:
        title = f"{title} ({cosine_title_suffix})"
    cg.fig.suptitle(title, y=1.02)
    cg.savefig(os.path.join(fig_dir, cosine_output_name), dpi=150, bbox_inches="tight")
    plt.close(cg.fig)

    # 2. PCA valence/arousal scatter on the emotion vectors themselves.
    V = np.stack([emotion_vectors[e] for e in emotions], axis=0)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(V)
    # PCA eigenvectors have arbitrary sign; anchor PC1 to "happy" (positive
    # valence) and PC2 to "nervous" (high arousal) so all models share the
    # same Russell-circumplex orientation.
    if "happy" in emotions and coords[emotions.index("happy"), 0] < 0:
        coords[:, 0] *= -1
    if "nervous" in emotions and coords[emotions.index("nervous"), 1] < 0:
        coords[:, 1] *= -1
    colors = []
    if valence_signs is None:
        valence_signs = {}
    for e in emotions:
        sign = valence_signs.get(e, 0)
        colors.append({1: "tab:blue", -1: "tab:red", 0: "tab:gray"}[sign])

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=60)
    for (x, y), e in zip(coords, emotions):
        ax.annotate(e, (x, y), fontsize=8, alpha=0.8)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} var)")
    pca_title = f"PCA of emotion vectors — {short}"
    if pca_title_suffix:
        pca_title = f"{pca_title} ({pca_title_suffix})"
    ax.set_title(pca_title)
    ax.axhline(0, color="lightgray", lw=0.5)
    ax.axvline(0, color="lightgray", lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, pca_output_name), dpi=150)
    plt.close(fig)

    # 3. Layer separation curve.
    sep = compute_layer_separation(activations, labels, emotions)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(len(sep)), sep, marker="o", lw=1.5)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Mean pairwise cosine distance")
    ax.set_title(f"Emotion separation by layer — {short}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "layer_separation.png"), dpi=150)
    plt.close(fig)

    # 4. Logit lens table (only if results provided).
    if logit_lens_results:
        rows = []
        for e in emotions:
            res = logit_lens_results.get(e, {})
            top = ", ".join(res.get("top_tokens", [])[:8])
            bot = ", ".join(res.get("bottom_tokens", [])[:8])
            rows.append([e, top, bot])
        # Disable mathtext: token strings can contain '$', '_', '\\' that
        # matplotlib would otherwise try to parse as math (e.g. "$_" pairs).
        with plt.rc_context({"text.parse_math": False}):
            fig, ax = plt.subplots(figsize=(14, max(3, 0.4 * len(rows))))
            ax.axis("off")
            table = ax.table(
                cellText=rows,
                colLabels=["Emotion", "Top tokens (+)", "Bottom tokens (-)"],
                cellLoc="left",
                loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.2)
            ll_title = f"Logit-lens readout — {short}"
            if logit_lens_title_suffix:
                ll_title = f"{ll_title} ({logit_lens_title_suffix})"
            ax.set_title(ll_title)
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, logit_lens_output_name), dpi=150, bbox_inches="tight")
            plt.close(fig)
