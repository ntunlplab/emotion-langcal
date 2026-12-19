# CODE REVIEW: PASSED - 2026-04-21
# Verified: Categories 3 (numerical), 6 (file I/O)
# UPDATED 2026-06-19: added compute_topic_paired_by_layer /
#   compute_emotion_centered_by_layer (Category 3 numerical; pending GPU verify).
"""Difference-in-means emotion vectors with PCA-based denoising.

Also provides two topic-aware vector definitions used by the follow-up
pipeline (see the paper, §3.1 and §5.3):
  A. topic-paired neutral shift  — compute_topic_paired_by_layer
  B. emotion-centered            — compute_emotion_centered_by_layer
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


class EmotionVectorComputer:
    """Compute per-emotion residual-stream directions at a chosen layer."""

    # ----- core computation -----

    @staticmethod
    def compute_difference_in_means(
        activations: np.ndarray,
        labels: List[str],
        emotions: List[str],
        target_layer: int,
        neutral_activations: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        """For each emotion: mean(emotion stories) - baseline at target_layer.

        When `neutral_activations` is provided, the baseline is the neutral
        activation mean for the target layer. Without it, this preserves the
        legacy behavior of using the overall story mean.
        """
        if activations.ndim != 3:
            raise ValueError(
                f"activations must be (n_stories, n_layers, hidden_dim); got shape {activations.shape}"
            )
        if len(labels) != activations.shape[0]:
            raise ValueError("labels length must match activations.shape[0]")
        if not (0 <= int(target_layer) < activations.shape[1]):
            raise ValueError(
                f"target_layer={target_layer} out of range for n_layers={activations.shape[1]}"
            )

        labels_arr = np.asarray(labels)
        layer_acts = activations[:, target_layer, :]  # (n_stories, hidden_dim)
        if neutral_activations is None:
            baseline_mean = layer_acts.mean(axis=0)
        else:
            if neutral_activations.ndim != 3:
                raise ValueError(
                    f"neutral_activations must be (n_neutral, n_layers, hidden_dim); "
                    f"got shape {neutral_activations.shape}"
                )
            if neutral_activations.shape[1:] != activations.shape[1:]:
                raise ValueError(
                    "neutral_activations layer/hidden dimensions must match activations"
                )
            baseline_mean = neutral_activations[:, target_layer, :].mean(axis=0)

        out: Dict[str, np.ndarray] = {}
        for emotion in emotions:
            mask = labels_arr == emotion
            if not mask.any():
                logger.warning("No stories found for emotion '%s'", emotion)
                continue
            emo_mean = layer_acts[mask].mean(axis=0)
            out[emotion] = (emo_mean - baseline_mean).astype(np.float32)
        return out

    @staticmethod
    def compute_difference_in_means_by_layer(
        activations: np.ndarray,
        labels: List[str],
        emotions: List[str],
        neutral_activations: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Return per-layer emotion vectors and neutral baseline means.

        activations: (n_stories, n_layers, hidden_dim)
        neutral_activations: (n_neutral, n_layers, hidden_dim)
        returns:
          raw_vectors_by_layer: {emotion: (n_layers, hidden_dim)}
          neutral_means: (n_layers, hidden_dim)
        """
        if activations.ndim != 3:
            raise ValueError(
                f"activations must be (n_stories, n_layers, hidden_dim); got shape {activations.shape}"
            )
        if neutral_activations.ndim != 3:
            raise ValueError(
                f"neutral_activations must be (n_neutral, n_layers, hidden_dim); "
                f"got shape {neutral_activations.shape}"
            )
        if activations.shape[1:] != neutral_activations.shape[1:]:
            raise ValueError(
                "activations and neutral_activations must have matching layer/hidden dimensions"
            )
        if len(labels) != activations.shape[0]:
            raise ValueError("labels length must match activations.shape[0]")
        if neutral_activations.shape[0] == 0:
            raise ValueError("neutral_activations must contain at least one row")

        labels_arr = np.asarray(labels)
        neutral_means = neutral_activations.mean(axis=0).astype(np.float32)
        out: Dict[str, np.ndarray] = {}
        for emotion in emotions:
            mask = labels_arr == emotion
            if not mask.any():
                logger.warning("No stories found for emotion '%s'", emotion)
                continue
            emotion_mean = activations[mask].mean(axis=0)
            out[emotion] = (emotion_mean - neutral_means).astype(np.float32)
        return out, neutral_means

    @staticmethod
    def compute_topic_paired_by_layer(
        activations: np.ndarray,
        labels: List[str],
        topics: List[str],
        emotions: List[str],
        neutral_label: str = "neutral",
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Topic-paired neutral-shift vectors (paper §3.1).

        For each emotion e and each topic t present for BOTH e and the neutral
        label, form the topic-level shift

            d_{t,e} = mean_k h(t, e, k) - mean_k h(t, neutral, k)

        then average over topics:  v_e = mean_t d_{t,e}.

        Each topic contributes exactly one shift regardless of how many stories
        it has, so topics with more (surviving) stories don't dominate. Topics
        an emotion has but neutral lacks (or vice-versa) are skipped with a
        warning.

        activations: (n_stories, n_layers, hidden_dim)
        labels:      length n_stories  (story emotion label, incl. neutral_label)
        topics:      length n_stories  (story topic, aligned to activations rows)
        returns:
          vectors_by_layer:      {emotion: (n_layers, hidden_dim)}
          neutral_mean_by_layer: (n_layers, hidden_dim)  # all neutral rows,
                                  the steering/projection baseline for version A
        """
        if activations.ndim != 3:
            raise ValueError(
                f"activations must be (n_stories, n_layers, hidden_dim); got shape {activations.shape}"
            )
        n_rows = activations.shape[0]
        if len(labels) != n_rows or len(topics) != n_rows:
            raise ValueError(
                f"labels ({len(labels)}) and topics ({len(topics)}) must both align "
                f"with activations rows ({n_rows})"
            )

        labels_arr = np.asarray(labels)
        topics_arr = np.asarray(topics)

        neutral_mask = labels_arr == neutral_label
        if not neutral_mask.any():
            raise ValueError(f"No rows carry the neutral label '{neutral_label}'.")

        neutral_topics = set(topics_arr[neutral_mask].tolist())
        neutral_topic_mean: Dict[str, np.ndarray] = {
            t: activations[neutral_mask & (topics_arr == t)].mean(axis=0)
            for t in neutral_topics
        }

        out: Dict[str, np.ndarray] = {}
        for emotion in emotions:
            emo_mask = labels_arr == emotion
            if not emo_mask.any():
                logger.warning("No stories found for emotion '%s'", emotion)
                continue
            emo_topics = set(topics_arr[emo_mask].tolist())
            shared = sorted(emo_topics & neutral_topics)
            missing = emo_topics - neutral_topics
            if missing:
                logger.warning(
                    "Emotion '%s': %d topic(s) have no neutral counterpart; skipping them.",
                    emotion, len(missing),
                )
            if not shared:
                raise ValueError(
                    f"Emotion '{emotion}' shares no topic with the neutral label; "
                    "cannot form topic-paired shifts."
                )
            diffs = [
                activations[emo_mask & (topics_arr == t)].mean(axis=0) - neutral_topic_mean[t]
                for t in shared
            ]
            out[emotion] = np.mean(np.stack(diffs, axis=0), axis=0).astype(np.float32)

        neutral_mean_by_layer = activations[neutral_mask].mean(axis=0).astype(np.float32)
        return out, neutral_mean_by_layer

    @staticmethod
    def compute_emotion_centered_by_layer(
        activations: np.ndarray,
        labels: List[str],
        emotions: List[str],
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Emotion-centered vectors (the LangCal inventory of §5.3).

            v_e = mean_{t,k} h(t, e, k) - mean_{e',t,k} h(t, e', k)

        i.e. each emotion mean minus the grand mean over all *emotion* rows
        (story-equal pooled weighting, matching the note's formula). The neutral
        label is excluded from both the per-emotion means and the centering
        baseline, so the returned vectors satisfy sum_e v_e ~= 0.

        activations: (n_stories, n_layers, hidden_dim)
        labels:      length n_stories
        emotions:    the emotion classes to center over and emit (neutral excluded)
        returns:
          vectors_by_layer:    {emotion: (n_layers, hidden_dim)}
          grand_mean_by_layer: (n_layers, hidden_dim)  # centering baseline
        """
        if activations.ndim != 3:
            raise ValueError(
                f"activations must be (n_stories, n_layers, hidden_dim); got shape {activations.shape}"
            )
        if len(labels) != activations.shape[0]:
            raise ValueError("labels length must match activations.shape[0]")

        labels_arr = np.asarray(labels)
        in_set = np.isin(labels_arr, list(emotions))
        if not in_set.any():
            raise ValueError("No rows match the requested emotions for centering.")

        grand_mean = activations[in_set].mean(axis=0).astype(np.float32)
        out: Dict[str, np.ndarray] = {}
        for emotion in emotions:
            mask = labels_arr == emotion
            if not mask.any():
                logger.warning("No stories found for emotion '%s'", emotion)
                continue
            emotion_mean = activations[mask].mean(axis=0)
            out[emotion] = (emotion_mean - grand_mean).astype(np.float32)
        return out, grand_mean

    @staticmethod
    def normalize_vector_dict_by_layer(
        vectors_by_layer: Dict[str, np.ndarray],
        eps: float = 1e-8,
    ) -> Dict[str, np.ndarray]:
        """L2-normalize every per-emotion vector independently at each layer."""
        normalized: Dict[str, np.ndarray] = {}
        for emotion, vectors in vectors_by_layer.items():
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(
                    f"vectors for emotion '{emotion}' must be (n_layers, hidden_dim); got {arr.shape}"
                )
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            normalized[emotion] = (arr / (norms + eps)).astype(np.float32)
        return normalized

    @staticmethod
    def project_out_directions(values: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """Remove a set of unit directions from one vector or a matrix of vectors."""
        arr = np.asarray(values, dtype=np.float64)
        dirs = np.asarray(directions, dtype=np.float64)
        if dirs.ndim != 2:
            raise ValueError(f"directions must be 2D; got shape {dirs.shape}")

        single = arr.ndim == 1
        matrix = arr.reshape(1, -1) if single else arr
        if matrix.ndim != 2:
            raise ValueError(f"values must be 1D or 2D; got shape {arr.shape}")
        if dirs.shape[1] != matrix.shape[1]:
            raise ValueError(
                f"direction dimension {dirs.shape[1]} does not match value dimension {matrix.shape[1]}"
            )
        if dirs.shape[0] == 0:
            projected = matrix
        else:
            norms = np.linalg.norm(dirs, axis=1, keepdims=True)
            unit_dirs = dirs / (norms + 1e-8)
            projected = matrix - (matrix @ unit_dirs.T) @ unit_dirs

        projected = projected.astype(np.float32)
        return projected[0] if single else projected

    @staticmethod
    def transform_activation_to_vector_space(
        activation: np.ndarray,
        activation_transform: dict,
    ) -> np.ndarray:
        """Map raw activation points into the denoised residual vector space."""
        if "overall_mean_activation" not in activation_transform:
            raise ValueError("activation_transform is missing 'overall_mean_activation'")
        if "neutral_pca_components" not in activation_transform:
            raise ValueError("activation_transform is missing 'neutral_pca_components'")

        act = np.asarray(activation, dtype=np.float32)
        mean = np.asarray(activation_transform["overall_mean_activation"], dtype=np.float32)
        directions = np.asarray(activation_transform["neutral_pca_components"], dtype=np.float32)

        if mean.ndim != 1:
            raise ValueError(f"overall_mean_activation must be 1D; got shape {mean.shape}")
        if act.shape[-1] != mean.shape[0]:
            raise ValueError(
                f"activation dimension {act.shape[-1]} does not match mean dimension {mean.shape[0]}"
            )

        residual = act - mean
        return EmotionVectorComputer.project_out_directions(residual, directions)

    @staticmethod
    def denoise(
        emotion_vectors: Dict[str, np.ndarray],
        neutral_activations: np.ndarray,
        variance_threshold: float = 0.50,
    ) -> Tuple[Dict[str, np.ndarray], PCA, int]:
        """Project out the top PCA directions of the neutral activations.

        neutral_activations: (n_neutral, hidden_dim) at the target layer.
        """
        if neutral_activations.ndim != 2:
            raise ValueError(
                f"neutral_activations must be 2D; got shape {neutral_activations.shape}"
            )
        max_components = min(neutral_activations.shape)
        pca = PCA(n_components=max_components, svd_solver="full")
        pca.fit(neutral_activations.astype(np.float64))

        cum_var = np.cumsum(pca.explained_variance_ratio_)
        n_components = int(np.searchsorted(cum_var, variance_threshold) + 1)
        n_components = max(1, min(n_components, max_components))
        logger.info(
            "Denoising: projecting out top %d PCs (cum. variance = %.3f) of neutral activations",
            n_components, cum_var[n_components - 1],
        )

        directions = pca.components_[:n_components]  # (k, hidden_dim), unit norm
        # Ensure unit norm despite any numerical drift.
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = directions / (norms + 1e-8)

        denoised: Dict[str, np.ndarray] = {}
        for emotion, vec in emotion_vectors.items():
            v = vec.astype(np.float64).copy()
            for d in directions:
                v = v - float(np.dot(v, d)) * d
            denoised[emotion] = v.astype(np.float32)

        return denoised, pca, n_components

    @staticmethod
    def denoise_by_layer(
        emotion_vectors_by_layer: Dict[str, np.ndarray],
        neutral_activations: np.ndarray,
        variance_threshold: float = 0.50,
    ) -> Tuple[Dict[str, np.ndarray], list[np.ndarray], list[np.ndarray], list[int]]:
        """Project out top neutral PCA directions independently for each layer."""
        if neutral_activations.ndim != 3:
            raise ValueError(
                f"neutral_activations must be (n_neutral, n_layers, hidden_dim); "
                f"got shape {neutral_activations.shape}"
            )
        n_layers = neutral_activations.shape[1]
        hidden_dim = neutral_activations.shape[2]
        for emotion, vectors in emotion_vectors_by_layer.items():
            arr = np.asarray(vectors)
            if arr.shape != (n_layers, hidden_dim):
                raise ValueError(
                    f"vectors for emotion '{emotion}' must have shape {(n_layers, hidden_dim)}; "
                    f"got {arr.shape}"
                )

        denoised: Dict[str, np.ndarray] = {
            emotion: np.zeros((n_layers, hidden_dim), dtype=np.float32)
            for emotion in emotion_vectors_by_layer
        }
        components_by_layer: list[np.ndarray] = []
        explained_by_layer: list[np.ndarray] = []
        n_components_by_layer: list[int] = []

        for layer in range(n_layers):
            layer_vectors = {
                emotion: np.asarray(vectors[layer], dtype=np.float32)
                for emotion, vectors in emotion_vectors_by_layer.items()
            }
            layer_denoised, pca, n_components = EmotionVectorComputer.denoise(
                emotion_vectors=layer_vectors,
                neutral_activations=neutral_activations[:, layer, :],
                variance_threshold=variance_threshold,
            )
            components = pca.components_[:n_components].astype(np.float32)
            component_norms = np.linalg.norm(components, axis=1, keepdims=True)
            components = components / (component_norms + 1e-8)
            components_by_layer.append(components)
            explained_by_layer.append(
                pca.explained_variance_ratio_[:n_components].astype(np.float32)
            )
            n_components_by_layer.append(int(n_components))
            for emotion, vector in layer_denoised.items():
                denoised[emotion][layer] = vector.astype(np.float32)

        return denoised, components_by_layer, explained_by_layer, n_components_by_layer

    # ----- I/O -----

    @staticmethod
    def save(
        vectors: Dict[str, np.ndarray],
        path: str,
        model_id: str,
        target_layer: int,
        extra: dict | None = None,
        raw_vectors: Dict[str, np.ndarray] | None = None,
        activation_transform: dict | None = None,
        vectors_by_layer: Dict[str, np.ndarray] | None = None,
        raw_vectors_by_layer: Dict[str, np.ndarray] | None = None,
        baseline: dict | None = None,
        layers: list[int] | None = None,
        activation_transform_by_layer: dict | None = None,
    ) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        hidden_dim = next(iter(vectors.values())).shape[0] if vectors else 0
        payload = {
            "vectors": vectors,
            "metadata": {
                "model_id": model_id,
                "target_layer": int(target_layer),
                "hidden_dim": int(hidden_dim),
                "emotions": list(vectors.keys()),
                **(extra or {}),
            },
        }
        if raw_vectors is not None:
            payload["raw_vectors"] = raw_vectors
        if activation_transform is not None:
            payload["activation_transform"] = activation_transform
        if vectors_by_layer is not None:
            payload["vectors_by_layer"] = vectors_by_layer
        if raw_vectors_by_layer is not None:
            payload["raw_vectors_by_layer"] = raw_vectors_by_layer
        if baseline is not None:
            payload["baseline"] = baseline
        if layers is not None:
            payload["layers"] = list(layers)
        if activation_transform_by_layer is not None:
            payload["activation_transform_by_layer"] = activation_transform_by_layer
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        logger.info("Saved %d emotion vectors to %s", len(vectors), path)

    @staticmethod
    def load(path: str) -> dict:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if "vectors" not in payload or "metadata" not in payload:
            raise ValueError(f"Invalid emotion-vector file (missing keys): {path}")
        md = payload["metadata"]
        for key in ("model_id", "target_layer", "hidden_dim", "emotions"):
            if key not in md:
                raise ValueError(f"Invalid emotion-vector file (metadata missing '{key}'): {path}")
        return payload
