#!/usr/bin/env python
# CODE REVIEW: PASSED - 2026-04-21
# Verified: Categories 2 (multi-GPU), 3 (numerical), 6 (file I/O)
"""Compute difference-in-means emotion vectors and apply PCA denoising.

Usage:
    python scripts/03_compute_vectors.py --family qwen --scale small --variant instruct

Loads activations, computes difference-in-means at the target layer, applies
neutral-activation PCA denoising, and saves the result.
Prints sanity-check logit-lens readouts for a few emotions.

These are not the paper's vectors. scripts/run_vectors.sh runs this script for the
payload layout and target layer, then scripts/rq1_rerun/02_topic_matched_vectors.py
replaces the vectors with the topic-matched contrast of Section 3.1 (no denoising).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import logging

import numpy as np

from src.common import (
    SUPPORTED_ACTIVATION_SPLITS,
    SUPPORTED_LANGUAGES,
    get_model_families,
    load_activations_with_splits,
    load_models_config,
    resolve_model_id,
    sanitize_artifact_suffix,
    set_seed,
    setup_logging,
    vectors_path,
)
from src.emotion_vectors import EmotionVectorComputer
from src.model_loader import ModelLoader

logger = logging.getLogger("scripts.03_compute_vectors")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", required=True, choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--skip_logit_lens", action="store_true",
                   help="Skip the post-compute logit-lens sanity check (saves a model load).")
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES),
                   help="Language partition to load activations from (default: en)")
    p.add_argument("--activation_suffix", default=None,
                   help="Optional activation filename suffix, e.g. skip_story50_neutral4.")
    p.add_argument("--vector_suffix", default=None,
                   help="Optional vector artifact suffix. Writes emotion_vectors.{suffix}.pkl.")
    p.add_argument("--no_denoise", action="store_true",
                   help="Skip neutral PCA denoising and save normalized neutral mean-difference vectors.")
    p.add_argument(
        "--splits",
        default="train,valid",
        help=("Comma-separated activation splits to concatenate when split-aware "
              "files exist (default: train,valid). Falls back to legacy "
              "activations.npy if no split files are present."),
    )
    return p.parse_args()


SANITY_EMOTIONS = ["happy", "sad", "angry", "calm", "grateful"]


def main() -> None:
    setup_logging()
    set_seed(42)
    args = parse_args()

    scale_cfg = resolve_model_id(args.scale, args.variant, args.family)
    model_id = scale_cfg["hf_id"]
    cfg = load_models_config()
    target_layer = ModelLoader.get_target_layer(scale_cfg)
    variance_threshold = float(cfg["denoising"]["variance_threshold"])

    activation_suffix = sanitize_artifact_suffix(args.activation_suffix)
    vector_suffix = sanitize_artifact_suffix(args.vector_suffix)

    requested_splits = tuple(
        s.strip() for s in args.splits.split(",") if s.strip()
    ) or SUPPORTED_ACTIVATION_SPLITS
    loaded = load_activations_with_splits(
        model_id, args.language,
        splits=requested_splits,
        activation_suffix=activation_suffix,
    )
    activations = loaded["activations"]
    neutral = loaded["neutral"]
    labels = loaded["labels"]
    emotions = sorted(set(labels) - {"neutral"})
    activation_source_desc = (
        ", ".join(f"{tag}:{path}" for tag, path in loaded["sources"].items())
    )
    # logger.info(
    #     "Loaded activations %s (layout=%s, sources={%s}), neutral %s, "
    #     "labels: %d emotions, target_layer=%d",
    #     activations.shape, loaded["layout"], activation_source_desc,
    #     neutral.shape, len(emotions), target_layer,
    # )

    computer = EmotionVectorComputer()
    raw_vectors_by_layer, neutral_means = computer.compute_difference_in_means_by_layer(
        activations=activations,
        labels=labels,
        emotions=emotions,
        neutral_activations=neutral,
    )
    n_layers = int(activations.shape[1])
    hidden_dim = int(activations.shape[2])

    if args.no_denoise:
        denoised_by_layer = raw_vectors_by_layer
        neutral_pca_components_by_layer = [
            np.zeros((0, hidden_dim), dtype=np.float32) for _ in range(n_layers)
        ]
        explained_by_layer = [
            np.zeros((0,), dtype=np.float32) for _ in range(n_layers)
        ]
        n_components_by_layer = [0 for _ in range(n_layers)]
    else:
        denoised_by_layer, neutral_pca_components_by_layer, explained_by_layer, n_components_by_layer = (
            computer.denoise_by_layer(
                emotion_vectors_by_layer=raw_vectors_by_layer,
                neutral_activations=neutral,
                variance_threshold=variance_threshold,
            )
        )

    vectors_by_layer = computer.normalize_vector_dict_by_layer(denoised_by_layer)
    vectors = {
        emotion: layer_vectors[target_layer].astype(np.float32)
        for emotion, layer_vectors in vectors_by_layer.items()
    }
    raw_vectors = {
        emotion: layer_vectors[target_layer].astype(np.float32)
        for emotion, layer_vectors in raw_vectors_by_layer.items()
    }

    neutral_pca_components = neutral_pca_components_by_layer[target_layer]
    neutral_pca_explained = explained_by_layer[target_layer]
    n_components = int(n_components_by_layer[target_layer])
    activation_transform = {
        "version": 1,
        "kind": "neutral_mean_residual_then_neutral_pca_projection",
        # Legacy key name kept for scripts/05_steering_experiment.py.
        "overall_mean_activation": neutral_means[target_layer].astype(np.float32),
        "neutral_pca_components": neutral_pca_components,
        "neutral_pca_explained_variance_ratio": neutral_pca_explained,
        "n_components_removed": int(n_components),
        "variance_threshold": float(variance_threshold),
    }
    activation_transform_by_layer = {
        "version": 1,
        "kind": "neutral_mean_residual_then_neutral_pca_projection",
        "neutral_pca_components_by_layer": neutral_pca_components_by_layer,
        "neutral_pca_explained_variance_ratio_by_layer": explained_by_layer,
        "n_components_removed_by_layer": [int(x) for x in n_components_by_layer],
        "variance_threshold": float(variance_threshold),
    }

    out_path = str(vectors_path(model_id, args.language, vector_suffix))
    computer.save(
        vectors=vectors,
        path=out_path,
        model_id=model_id,
        target_layer=target_layer,
        extra={
            "variance_threshold": variance_threshold,
            "n_components_removed": int(n_components),
            "n_components_removed_by_layer": [int(x) for x in n_components_by_layer],
            "n_layers": n_layers,
            "hidden_dim": hidden_dim,
            "variant": args.variant,
            "scale": args.scale,
            "family": args.family,
            "activation_suffix": activation_suffix,
            "vector_suffix": vector_suffix,
            "activation_layout": loaded["layout"],
            "activation_sources": loaded["sources"],
            "activation_split_membership_summary": {
                s: int(loaded["split_membership"].count(s))
                for s in set(loaded["split_membership"])
            } if loaded["split_membership"] else None,
            "baseline": "neutral",
            "denoising_enabled": not bool(args.no_denoise),
        },
        raw_vectors=raw_vectors,
        activation_transform=activation_transform,
        vectors_by_layer=vectors_by_layer,
        raw_vectors_by_layer=raw_vectors_by_layer,
        baseline={"type": "neutral", "means": neutral_means.astype(np.float32)},
        layers=list(range(n_layers)),
        activation_transform_by_layer=activation_transform_by_layer,
    )
    logger.info(
        "Saved %d per-layer emotion vector sets and activation transforms to %s",
        len(vectors_by_layer),
        out_path,
    )

    if args.skip_logit_lens:
        return

    # Sanity: print logit-lens readout for a few known emotions.
    from src.validation import logit_lens

    # logger.info("Loading model for logit-lens sanity check (this duplicates the weights)...")
    model, tokenizer = ModelLoader(
        model_id=model_id,
        trust_remote_code=bool(scale_cfg.get("trust_remote_code", False)),
    ).load()
    present = [e for e in SANITY_EMOTIONS if e in vectors]
    subset = {e: vectors[e] for e in present}
    ll = logit_lens(subset, model, tokenizer, top_k=10)
    print("\n----- Logit-lens sanity check -----")
    for e in present:
        print(f"\n[{e}]")
        print("  top:    ", ll[e]["top_tokens"])
        print("  bottom: ", ll[e]["bottom_tokens"])
    print("-----------------------------------\n")


if __name__ == "__main__":
    main()
