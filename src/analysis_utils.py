# CODE REVIEW: PENDING
"""Shared helpers for the follow-up analysis scripts (scripts/followup/05_validation.py,
07_steering_causal.py and the steering reports). Loading, projection scoring, and the
common matplotlib figures live here so the scripts stay thin orchestration wrappers.

Outputs of those scripts go to a top-level ``analysis/<model_tag>/`` tree (kept
separate from ``outputs/``), with a single assembled ``report.md``.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable

import numpy as np

from . import ANALYSIS_DIR, OUTPUTS_DIR
from .common import load_split_activations_with_topics, vectors_path
from .emotion_metadata import EMOTION_METADATA
from .emotion_vectors import EmotionVectorComputer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def analysis_dir(model_tag: str) -> Path:
    p = ANALYSIS_DIR / model_tag
    p.mkdir(parents=True, exist_ok=True)
    return p


def inject_layers_below(target_layer: int, n: int = 3) -> list[int]:
    """Steering injection layers = the `n` decoder layers immediately BELOW the
    readout/target layer, so that the read at the target layer reflects real forward
    propagation of the intervention (scripts/followup/07_steering_causal.py).
    For target_layer=28, n=3 -> [25, 26, 27]."""
    return [l for l in range(target_layer - n, target_layer) if l >= 0]


def instruments_dir(language: str, model_tag: str) -> Path:
    p = OUTPUTS_DIR / language / "instruments" / model_tag
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_vectors(model_id: str, language: str, method: str, protocol: str):
    """Return (emotions, vec_dict{e->unit vec}, transform, meta) or None."""
    suffix = method if protocol == "full" else f"{method}.trainonly"
    path = vectors_path(model_id, language, suffix)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        payload = pickle.load(f)
    emotions = list(payload["metadata"]["emotions"])
    vec_dict = {e: np.asarray(payload["vectors"][e], dtype=np.float32) for e in emotions}
    return emotions, vec_dict, payload["activation_transform"], payload["metadata"]


def load_vectors_by_layer(model_id: str, language: str, method: str, protocol: str,
                          suffix: str = "alllayer"):
    """Return (layers list, {e: {layer: unit vec}}) from a --store_all_layers pkl
    (written with --vector_suffix `suffix`), or None if absent / not all-layer.

    Used by the per-layer own-vector steering experiment: at layer l inject the
    emotion vector COMPUTED at layer l. Vectors in the pkl are already unit-norm."""
    base = method if protocol == "full" else f"{method}.trainonly"
    path = vectors_path(model_id, language, f"{base}.{suffix}")
    if not path.exists():
        return None
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if "vectors_by_layer" not in payload or "layers" not in payload:
        return None
    layers = [int(l) for l in payload["layers"]]
    pos = {l: i for i, l in enumerate(layers)}
    vbl = payload["vectors_by_layer"]
    out = {e: {l: np.asarray(arr[pos[l]], dtype=np.float32) for l in layers}
           for e, arr in vbl.items()}
    return layers, out


def load_layer_activations(model_id: str, language: str, split: str, target_layer: int):
    """Return (X (n,hidden) float64, labels np.ndarray) at the target layer, or None."""
    try:
        loaded = load_split_activations_with_topics(model_id, language, splits=(split,))
    except (FileNotFoundError, IOError):
        return None
    acts = loaded["activations"]
    li = list(loaded["layer_indices"])
    pos = 0 if acts.shape[1] == 1 else (li.index(target_layer) if target_layer in li else None)
    if pos is None:
        raise SystemExit(f"target layer {target_layer} not in stored layers {li} ({language})")
    return acts[:, pos, :].astype(np.float64), np.asarray(loaded["labels"])


# --------------------------------------------------------------------------- #
# projection scoring
# --------------------------------------------------------------------------- #
def projection_scores(X: np.ndarray, transform: dict, emotions: list[str],
                      vec_dict: dict) -> np.ndarray:
    """(n, n_emotions) projection of activations onto the unit emotion directions."""
    Xt = EmotionVectorComputer.transform_activation_to_vector_space(X, transform)
    V = np.stack([vec_dict[e] for e in emotions], axis=0)        # (n_emotions, hidden)
    return Xt @ V.T


def ranking_metrics(scores: np.ndarray, gold_idx: np.ndarray, n_emotions: int):
    """top-1/top-3/MRR overall + per-emotion top-1 + confusion + predictions."""
    order = np.argsort(-scores, axis=1)
    pred = order[:, 0]
    rank_of_gold = (order == gold_idx[:, None]).argmax(axis=1) + 1
    top1 = (pred == gold_idx)
    top3_hit = np.any(order[:, :3] == gold_idx[:, None], axis=1)
    rr = 1.0 / rank_of_gold
    overall = {"support": int(len(gold_idx)),
               "top1": float(top1.mean()), "top3": float(top3_hit.mean()), "mrr": float(rr.mean())}
    per_emotion_top1 = {}
    confusion = np.zeros((n_emotions, n_emotions), dtype=np.int64)
    for g, p in zip(gold_idx, pred):
        confusion[g, p] += 1
    for e in range(n_emotions):
        mask = gold_idx == e
        if mask.any():
            per_emotion_top1[e] = float(top1[mask].mean())
    return overall, per_emotion_top1, confusion, pred


# --------------------------------------------------------------------------- #
# ordering / geometry
# --------------------------------------------------------------------------- #
def emotion_order(classes: list[str]) -> list[int]:
    def key(e: str):
        m = EMOTION_METADATA.get(e, {})
        return (float(m.get("valence_score", 0.0)), float(m.get("arousal", 0.0)))
    return sorted(range(len(classes)), key=lambda i: key(classes[i]))


def cosine_matrix(emotions: list[str], vec_dict: dict, mean_center: bool = False) -> np.ndarray:
    """Emotion-emotion cosine matrix. With mean_center=True, subtract the mean
    vector over emotions first — this removes the shared common component so the
    relational (valence/arousal) structure becomes visible."""
    V = np.stack([vec_dict[e] for e in emotions], axis=0)
    if mean_center:
        V = V - V.mean(axis=0, keepdims=True)
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    return Vn @ Vn.T


# --------------------------------------------------------------------------- #
# generic figures
# --------------------------------------------------------------------------- #
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_emotion_language_heatmap(matrix: np.ndarray, emotions: list[str], languages: list[str],
                                  title: str, out_path: Path, *, cbar_label: str,
                                  vmin=0.0, vmax=1.0, cmap="viridis", sort_by: str = "mean"):
    """matrix shape (n_emotions, n_languages). sort_by: 'mean' = order emotions by
    their mean value across languages (descending, most readable for performance);
    'valence' = fixed valence/arousal order (for structural comparison).

    Note: rows are a SHARED axis, so emotions can't be sorted independently per
    language; 'mean' is the closest single-order equivalent."""
    plt = _mpl()
    if sort_by == "valence":
        order = emotion_order(emotions)
    else:
        order = list(np.argsort(-np.nan_to_num(np.nanmean(matrix, axis=1), nan=-np.inf)))
    labels = [emotions[i] for i in order]
    M = matrix[order, :]
    fig, ax = plt.subplots(figsize=(max(4, len(languages) * 1.1 + 2), max(6, len(emotions) * 0.34)))
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(languages))); ax.set_xticklabels(languages)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(languages)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if M[i, j] < (vmin + vmax) / 2 else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label=cbar_label)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_grouped_bar(rows: dict[str, dict[str, float]], metric_order: list[str],
                     metric_labels: list[str], title: str, out_path: Path,
                     ylabel="score", chance: float | None = None):
    """rows: {language: {metric: value}}. One group of bars per language."""
    plt = _mpl()
    langs = list(rows.keys())
    x = np.arange(len(metric_order))
    w = 0.8 / max(1, len(langs))
    fig, ax = plt.subplots(figsize=(max(6, len(metric_order) * 1.6), 4))
    for i, lg in enumerate(langs):
        vals = [rows[lg][m] for m in metric_order]
        bars = ax.bar(x + i * w, vals, w, label=lg)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6)
    if chance is not None:
        ax.axhline(chance, color="grey", ls="--", lw=1, label=f"chance {chance:.2f}")
    ax.set_xticks(x + w * (len(langs) - 1) / 2); ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, ncol=min(len(langs) + 1, 5))
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_simple_bar(values: dict[str, float], title: str, out_path: Path,
                    ylabel="score", chance: float | None = None):
    """One bar per language."""
    plt = _mpl()
    langs = list(values.keys())
    vals = [values[lg] for lg in langs]
    fig, ax = plt.subplots(figsize=(max(4, len(langs) * 1.1 + 1), 4))
    bars = ax.bar(langs, vals, color="#4c72b0")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    if chance is not None:
        ax.axhline(chance, color="grey", ls="--", lw=1, label=f"chance {chance:.2f}")
        ax.legend(fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_confusion_grid(panels: list[tuple[str, np.ndarray, list[str]]], title: str, out_path: Path):
    """panels: list of (language, confusion (n,n), classes). Row-normalized small-multiples."""
    plt = _mpl()
    n = len(panels)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 6.0, nrow * 5.6), squeeze=False)
    im = None
    for idx, (lang, conf, classes) in enumerate(panels):
        ax = axes[idx // ncol][idx % ncol]
        order = emotion_order(classes)
        labels = [classes[i] for i in order]
        cm = conf[np.ix_(order, order)].astype(np.float64)
        rs = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
        im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=5)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=5)
        ax.set_title(lang, fontsize=11)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    fig.suptitle(title, fontsize=12)
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="row-normalized (recall)")
    fig.savefig(out_path, dpi=130, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------------- #
# report assembly (one report.md per model from section fragments)
# --------------------------------------------------------------------------- #
def write_section(model_tag: str, order_key: str, lines: Iterable[str]) -> None:
    sec_dir = analysis_dir(model_tag) / "sections"
    sec_dir.mkdir(parents=True, exist_ok=True)
    (sec_dir / f"{order_key}.md").write_text("\n".join(lines), encoding="utf-8")


def assemble_report(model_tag: str, model_id: str, languages: list[str]) -> Path:
    from datetime import date
    ad = analysis_dir(model_tag)
    sec_dir = ad / "sections"
    header = [
        f"# Emotion-vector analysis: `{model_tag}`\n",
        f"- Model: `{model_id}`",
        f"- Languages: {', '.join(languages)}",
        "- Target layer: fixed at 2/3 depth unless set explicitly; vectors estimated on the train split only",
        f"- Generated: {date.today().isoformat()}\n",
    ]
    body = []
    if sec_dir.exists():
        for f in sorted(sec_dir.glob("*.md")):
            body.append(f.read_text(encoding="utf-8"))
            body.append("")
    out = ad / "report.md"
    out.write_text("\n".join(header) + "\n" + "\n".join(body), encoding="utf-8")
    return out
