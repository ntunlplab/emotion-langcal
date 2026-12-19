"""Projection scoring utilities for per-layer emotion vectors."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

from .emotion_vectors import EmotionVectorComputer


def stack_vectors_by_layer(
    vectors_by_layer: Dict[str, np.ndarray],
    emotion_labels: Iterable[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return vectors as (n_emotions, n_layers, hidden_dim)."""
    emotions = list(emotion_labels) if emotion_labels is not None else list(vectors_by_layer)
    if not emotions:
        raise ValueError("vectors_by_layer must contain at least one emotion")
    missing = [emotion for emotion in emotions if emotion not in vectors_by_layer]
    if missing:
        raise ValueError(f"Missing vector(s) for emotion(s): {missing}")
    vectors = [np.asarray(vectors_by_layer[emotion], dtype=np.float32) for emotion in emotions]
    first_shape = vectors[0].shape
    if len(first_shape) != 2:
        raise ValueError(f"per-layer vectors must be 2D; got {first_shape}")
    for emotion, vector in zip(emotions, vectors):
        if vector.shape != first_shape:
            raise ValueError(
                f"Vector shape for '{emotion}' is {vector.shape}; expected {first_shape}"
            )
    return np.stack(vectors, axis=0).astype(np.float32), emotions


def project_onto_vectors_by_layer(
    activations: np.ndarray,
    vectors_by_layer: Dict[str, np.ndarray],
    baseline_means: np.ndarray,
    *,
    emotion_labels: Iterable[str] | None = None,
    pca_components_by_layer: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Project activations onto per-layer emotion directions.

    activations: (n_examples, n_layers, hidden_dim)
    vectors_by_layer: {emotion: (n_layers, hidden_dim)}
    baseline_means: (n_layers, hidden_dim)
    return: (scores, emotion_labels), where scores is (n_examples, n_layers, n_emotions)
    """
    acts = np.asarray(activations, dtype=np.float32)
    baseline = np.asarray(baseline_means, dtype=np.float32)
    if acts.ndim != 3:
        raise ValueError(f"activations must be 3D; got shape {acts.shape}")
    if baseline.shape != acts.shape[1:]:
        raise ValueError(
            f"baseline_means shape {baseline.shape} must match activations layer/hidden shape {acts.shape[1:]}"
        )

    vectors, emotions = stack_vectors_by_layer(vectors_by_layer, emotion_labels)
    if vectors.shape[1:] != acts.shape[1:]:
        raise ValueError(
            f"vector layer/hidden shape {vectors.shape[1:]} must match activations {acts.shape[1:]}"
        )

    centered = acts - baseline[None, :, :]
    if pca_components_by_layer is not None:
        if len(pca_components_by_layer) != acts.shape[1]:
            raise ValueError(
                f"Expected {acts.shape[1]} PCA component arrays; got {len(pca_components_by_layer)}"
            )
        transformed = np.empty_like(centered, dtype=np.float32)
        for layer, components in enumerate(pca_components_by_layer):
            comp_arr = np.asarray(components, dtype=np.float32)
            if comp_arr.size == 0:
                transformed[:, layer, :] = centered[:, layer, :]
            else:
                transformed[:, layer, :] = EmotionVectorComputer.project_out_directions(
                    centered[:, layer, :],
                    comp_arr,
                )
    else:
        transformed = centered

    scores = np.einsum("blh,elh->ble", transformed, vectors).astype(np.float32)
    return scores, emotions
