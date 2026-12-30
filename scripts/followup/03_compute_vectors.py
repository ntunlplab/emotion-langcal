#!/usr/bin/env python
# CODE REVIEW: PASSED - 2026-06-19
# Verified: Categories 3 (numerical), 6 (file I/O)
"""Compute emotion vectors in two topic-aware definitions.

Both are built from the SAME stored activations, where the neutral baseline is
the generated neutral *stories* (rows with label == "neutral", topic-aligned):

  A. topic_paired      v_e = mean_t [ mean_k h(t,e,k) - mean_k h(t,neutral,k) ]
  B. emotion_centered  v_e = mean_{t,k} h(t,e,k) - mean_{e',t,k} h(t,e',k)
                       (neutral excluded from the centering set and the output)

Per (model, language) it writes, by default, both methods. The split protocol
is encoded in the filename suffix:
  --splits train         -> emotion_vectors.<method>.trainonly.pkl
  --splits train,valid   -> emotion_vectors.<method>.pkl   (full)

The target layer is fixed at round(n_layers * 2/3): 27 for Ministral-3 14B, 24 for
Qwen-3 8B, 28 for Gemma-4 E4B, and 19 for Qwen-2.5 7B. That layer's vector is the
single-layer steering direction of the fixed-addition arms, and 05_validation.py builds
the probe instruments there. 07_steering_causal.py takes its read-out and injection
layers from --target_layer instead (18 and 15-17 for Qwen-2.5 7B in the paper runs), so
for Qwen-2.5 7B the injected direction sits one layer above the read-out layer; the
paper's runs were made this way. By default only that layer's
vector is stored (the activations are usually single-layer too — see script 02's
--store_layers); pass --store_all_layers (with all-layer activations) to keep
per-layer vectors for a layer-separation study. Un-normalized raw vectors are NOT
stored — they're recomputable from the activations. PCA denoising is OFF by
default (the matched/centered designs already remove most nuisance); --denoise
re-enables neutral-PCA projection as an ablation.

Usage:
    python scripts/followup/03_compute_vectors.py --family llama --scale medium --variant instruct --language en --splits train
    python scripts/followup/03_compute_vectors.py --family llama --scale medium --variant instruct --language en --splits train,valid
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import logging

import numpy as np

from src.common import (
    SUPPORTED_LANGUAGES,
    get_model_families,
    load_models_config,
    load_split_activations_with_topics,
    resolve_emotions,
    resolve_model_id,
    sanitize_artifact_suffix,
    set_seed,
    setup_logging,
    vectors_path,
)
from src.emotion_vectors import EmotionVectorComputer
from src.model_loader import ModelLoader

logger = logging.getLogger("scripts.03_compute_vectors")

METHOD_CHOICES = ("topic_paired", "emotion_centered")
SANITY_EMOTIONS = ["happy", "sad", "angry", "calm", "grateful"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="llama", choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES),
                   help="Language partition to load activations from (default: en)")
    p.add_argument("--methods", default=",".join(METHOD_CHOICES),
                   help="Comma-separated vector methods to compute (default: both).")
    p.add_argument("--emotions", default="core20",
                   help="Emotion set to emit (default core20; neutral is always the baseline, never emitted).")
    p.add_argument("--splits", default="train",
                   help="Comma-separated activation splits to use (default: train). "
                        "Use 'train,valid' for the full protocol.")
    p.add_argument("--target_layer_fraction", type=float, default=2.0 / 3.0,
                   help="Target layer = round(n_layers * fraction). Default 2/3.")
    p.add_argument("--denoise", action="store_true",
                   help="Enable neutral-PCA denoising (OFF by default).")
    p.add_argument("--store_all_layers", action="store_true",
                   help=("Also store per-layer vectors in the pkl (only meaningful if the "
                         "activations were extracted with --store_layers all). Default: store "
                         "only the target-layer vector to keep pkls small."))
    p.add_argument("--activation_suffix", default=None,
                   help="Optional activation filename suffix, e.g. skip50 (must match script 02).")
    p.add_argument("--vector_suffix", default=None,
                   help="Optional extra suffix appended after <method>[.trainonly].")
    p.add_argument("--skip_logit_lens", action="store_true",
                   help="Skip the post-compute logit-lens sanity check (avoids a model load).")
    return p.parse_args()


def main() -> None:
    setup_logging()
    set_seed(42)
    args = parse_args()

    scale_cfg = resolve_model_id(args.scale, args.variant, args.family)
    model_id = scale_cfg["hf_id"]
    cfg = load_models_config()
    variance_threshold = float(cfg["denoising"]["variance_threshold"])

    n_layers = int(scale_cfg["n_layers"])
    frac = float(args.target_layer_fraction)
    target_layer = max(0, min(int(round(n_layers * frac)), n_layers - 1))

    requested_splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    if not requested_splits:
        raise SystemExit("--splits resolved to empty.")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHOD_CHOICES]
    if unknown:
        raise SystemExit(f"Unknown method(s) {unknown}; choose from {METHOD_CHOICES}.")

    activation_suffix = sanitize_artifact_suffix(args.activation_suffix)
    loaded = load_split_activations_with_topics(
        model_id, args.language,
        splits=requested_splits,
        activation_suffix=activation_suffix,
    )
    activations = loaded["activations"]
    labels = loaded["labels"]
    topics = loaded["topics"]
    layer_indices = list(loaded["layer_indices"])
    emotions = resolve_emotions(args.emotions)
    hidden_dim = int(activations.shape[2])

    # Map the absolute target layer to its column in the stored activations.
    # With --store_layers target (the main protocol) the file holds only that
    # layer, so target_pos == 0; with --store_layers all it equals target_layer.
    if target_layer not in layer_indices:
        raise SystemExit(
            f"Target layer {target_layer} (round({n_layers}*{frac:.4f})) is not among the "
            f"stored activation layers {layer_indices}. Re-extract (script 02) with a matching "
            f"--target_layer_fraction, or with --store_layers all."
        )
    target_pos = layer_indices.index(target_layer)
    n_stored = activations.shape[1]
    store_all = bool(args.store_all_layers) and n_stored > 1

    labels_arr = np.asarray(labels)
    neutral_acts = activations[labels_arr == "neutral"]
    logger.info(
        "Loaded activations %s (layout=%s, splits=%s, stored_layers=%s); %d emotions, "
        "%d neutral rows, target_layer=%d -> column %d",
        activations.shape, loaded["layout"], list(requested_splits), layer_indices,
        len(emotions), int(neutral_acts.shape[0]), target_layer, target_pos,
    )

    computer = EmotionVectorComputer()
    protocol = "trainonly" if set(requested_splits) == {"train"} else None

    last_vectors: dict[str, np.ndarray] = {}
    for method in methods:
        if method == "topic_paired":
            if not topics:
                raise SystemExit(
                    "topic_paired needs topics.<split>.json (not found); re-run script 02 "
                    "to write per-row topics."
                )
            raw_by_layer, baseline_by_layer = computer.compute_topic_paired_by_layer(
                activations, labels, topics, emotions,
            )
            baseline_type = "neutral"
            transform_kind = "neutral_mean_residual_then_neutral_pca_projection"
        else:  # emotion_centered
            raw_by_layer, baseline_by_layer = computer.compute_emotion_centered_by_layer(
                activations, labels, emotions,
            )
            baseline_type = "emotion_grandmean"
            transform_kind = "emotion_grandmean_residual_then_neutral_pca_projection"

        # ---- optional neutral-PCA denoise (off by default) ----
        if args.denoise:
            if neutral_acts.shape[0] == 0:
                raise SystemExit("--denoise needs neutral-label rows for PCA; found none.")
            denoised_by_layer, comps_by_layer, expl_by_layer, ncomp_by_layer = (
                computer.denoise_by_layer(
                    emotion_vectors_by_layer=raw_by_layer,
                    neutral_activations=neutral_acts,
                    variance_threshold=variance_threshold,
                )
            )
        else:
            denoised_by_layer = raw_by_layer
            comps_by_layer = [np.zeros((0, hidden_dim), dtype=np.float32) for _ in range(n_stored)]
            expl_by_layer = [np.zeros((0,), dtype=np.float32) for _ in range(n_stored)]
            ncomp_by_layer = [0 for _ in range(n_stored)]

        vectors_by_layer = computer.normalize_vector_dict_by_layer(denoised_by_layer)
        vectors = {
            emotion: layer_vectors[target_pos].astype(np.float32)
            for emotion, layer_vectors in vectors_by_layer.items()
        }

        activation_transform = {
            "version": 1,
            "kind": transform_kind,
            # Legacy key name kept for downstream steering/scoring compatibility.
            "overall_mean_activation": baseline_by_layer[target_pos].astype(np.float32),
            "neutral_pca_components": comps_by_layer[target_pos],
            "neutral_pca_explained_variance_ratio": expl_by_layer[target_pos],
            "n_components_removed": int(ncomp_by_layer[target_pos]),
            "variance_threshold": float(variance_threshold),
        }

        suffix_parts = [method]
        if protocol:
            suffix_parts.append(protocol)
        if args.vector_suffix:
            suffix_parts.append(sanitize_artifact_suffix(args.vector_suffix))
        out_suffix = ".".join(suffix_parts)
        out_path = str(vectors_path(model_id, args.language, out_suffix))

        # Slim payload by default: only the target-layer vector + its transform.
        # raw (un-normalized) vectors and per-layer arrays are recomputable from
        # the stored activations, so they're omitted unless --store_all_layers.
        optional_kwargs: dict = {}
        if store_all:
            optional_kwargs.update(
                vectors_by_layer=vectors_by_layer,
                raw_vectors_by_layer=raw_by_layer,
                layers=list(layer_indices),
                activation_transform_by_layer={
                    "version": 1,
                    "kind": transform_kind,
                    "neutral_pca_components_by_layer": comps_by_layer,
                    "neutral_pca_explained_variance_ratio_by_layer": expl_by_layer,
                    "n_components_removed_by_layer": [int(x) for x in ncomp_by_layer],
                    "variance_threshold": float(variance_threshold),
                },
            )

        computer.save(
            vectors=vectors,
            path=out_path,
            model_id=model_id,
            target_layer=target_layer,
            extra={
                "method": method,
                "baseline": baseline_type,
                "splits": list(requested_splits),
                "split_protocol": protocol or "full",
                "target_layer_fraction": frac,
                "n_layers": n_layers,
                "stored_layer_indices": list(layer_indices),
                "target_layer_position": int(target_pos),
                "hidden_dim": hidden_dim,
                "family": args.family,
                "scale": args.scale,
                "variant": args.variant,
                "activation_suffix": activation_suffix,
                "vector_suffix": out_suffix,
                "activation_layout": loaded["layout"],
                "activation_sources": loaded["sources"],
                "denoising_enabled": bool(args.denoise),
                "n_components_removed": int(ncomp_by_layer[target_pos]),
                "stored_all_layers": bool(store_all),
                "emotions": list(vectors.keys()),
            },
            activation_transform=activation_transform,
            baseline={
                "type": baseline_type,
                "means": (
                    baseline_by_layer.astype(np.float32) if store_all
                    else baseline_by_layer[target_pos].astype(np.float32)
                ),
            },
            **optional_kwargs,
        )
        logger.info(
            "[%s] Saved %d emotion vectors (target_layer=%d, denoise=%s, store_all_layers=%s) -> %s",
            method, len(vectors), target_layer, bool(args.denoise), store_all, out_path,
        )
        last_vectors = vectors

    if args.skip_logit_lens:
        return

    # Sanity: logit-lens readout for a few known emotions (uses the last method).
    from src.validation import logit_lens

    model, tokenizer = ModelLoader(
        model_id=model_id,
        trust_remote_code=bool(scale_cfg.get("trust_remote_code", False)),
    ).load()
    present = [e for e in SANITY_EMOTIONS if e in last_vectors]
    subset = {e: last_vectors[e] for e in present}
    ll = logit_lens(subset, model, tokenizer, top_k=10)
    print("\n----- Logit-lens sanity check (last method) -----")
    for e in present:
        print(f"\n[{e}]")
        print("  top:    ", ll[e]["top_tokens"])
        print("  bottom: ", ll[e]["bottom_tokens"])
    print("-------------------------------------------------\n")


if __name__ == "__main__":
    main()
