# CODE REVIEW: PASSED - 2026-04-21
# Verified: Categories 1 (HF hooks), 2 (multi-GPU), 4 (data pipeline), 6 (file I/O)
# UPDATED 2026-06-19: extract() gained `layer_indices` to capture only a subset
#   of decoder layers (Category 1 hooks / 4 data; pending GPU re-verify).
"""Residual-stream activation extractor using native HuggingFace forward hooks."""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import torch
from tqdm import tqdm

from .model_loader import find_decoder_layers, get_hidden_size, get_model_input_device
from .text_utils import strip_reasoning_blocks

logger = logging.getLogger(__name__)


class ActivationQualityError(RuntimeError):
    """Raised when a forward pass completes but captured activations look invalid."""


class ActivationExtractor:
    """Capture per-layer residual-stream activations, mean-pooled over valid tokens."""

    def __init__(self, max_seq_length: int = 512):
        self.max_seq_length = max_seq_length

    # ----- hooks -----

    def _register_hooks(self, model, layer_indices: List[int], sink: List[List[torch.Tensor]]) -> List:
        """Register forward hooks on the requested decoder layers.

        `layer_indices` lists the absolute decoder-layer indices to capture. The
        sink has one slot per requested layer (slot position == index into
        `layer_indices`); each inner list collects the per-batch CPU tensor
        output (captured with .detach().float().cpu()).
        """
        handles = []
        structure_logged = False

        def make_hook(slot: int, layer_idx: int):
            def hook(_module, _inputs, output):
                nonlocal structure_logged
                if not structure_logged:
                    if isinstance(output, tuple):
                        shapes = [
                            tuple(x.shape) if torch.is_tensor(x) else type(x).__name__
                            for x in output
                        ]
                        logger.debug("Decoder layer hook output tuple structure: %s", shapes)
                    else:
                        shape = tuple(output.shape) if torch.is_tensor(output) else type(output).__name__
                        logger.debug("Decoder layer hook output structure: %s", shape)
                    structure_logged = True
                # Decoder layers may return extra router/cache tensors; the
                # residual stream remains the first tensor output.
                hidden = output[0] if isinstance(output, tuple) else output
                if not torch.is_tensor(hidden):
                    raise ActivationQualityError(
                        f"Decoder layer {layer_idx} hook returned {type(hidden).__name__}, "
                        "expected a tensor residual stream."
                    )
                sink[slot].append(hidden.detach().to("cpu", dtype=torch.float32))
            return hook

        decoder_layers, layer_path = find_decoder_layers(model)
        max_idx = max(layer_indices)
        if len(decoder_layers) <= max_idx:
            raise ActivationQualityError(
                f"Model has only {len(decoder_layers)} decoder layers at {layer_path}, "
                f"but layer index {max_idx} was requested."
            )
        logger.debug("Registering activation hooks on %s for layers %s", layer_path, layer_indices)
        for slot, layer_idx in enumerate(layer_indices):
            handles.append(decoder_layers[layer_idx].register_forward_hook(make_hook(slot, layer_idx)))
        return handles

    def _remove_hooks(self, handles: List) -> None:
        for h in handles:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                logger.warning("Failed to remove a hook handle.", exc_info=True)

    # ----- quality checks -----

    def _validate_batch_captures(
        self,
        sink: List[List[torch.Tensor]],
        *,
        expected_batch: int,
        expected_seq_len: int,
        hidden_dim: int,
        batch_start: int,
    ) -> None:
        """Verify every captured slot has exactly one residual stream."""
        expected_shape = (expected_batch, expected_seq_len, hidden_dim)
        for slot, captures in enumerate(sink):
            if len(captures) != 1:
                raise ActivationQualityError(
                    f"Forward pass quality check failed for batch starting at row {batch_start}: "
                    f"capture slot {slot} expected exactly 1 hook capture, got {len(captures)}."
                )
            hidden = captures[0]
            actual_shape = tuple(hidden.shape)
            if actual_shape != expected_shape:
                raise ActivationQualityError(
                    f"Forward pass quality check failed for batch starting at row {batch_start}: "
                    f"capture slot {slot} activation shape {actual_shape}, expected {expected_shape}."
                )

    def _validate_pooled_activation(self, pooled: np.ndarray, *, row_idx: int) -> None:
        """Verify the saved per-example activation is finite and populated."""
        if not np.isfinite(pooled).all():
            raise ActivationQualityError(
                f"Activation quality check failed for row {row_idx}: pooled activation contains NaN/Inf."
            )

        layer_norms = np.linalg.norm(pooled, axis=1)
        zero_layers = np.where(layer_norms == 0.0)[0]
        if len(zero_layers) > 0:
            preview = ", ".join(str(int(i)) for i in zero_layers[:8])
            suffix = "..." if len(zero_layers) > 8 else ""
            raise ActivationQualityError(
                f"Activation quality check failed for row {row_idx}: "
                f"zero activation vector at layer(s) {preview}{suffix}."
            )

    # ----- extraction -----

    def extract(
        self,
        texts: List[str],
        model,
        tokenizer,
        n_layers: int,
        batch_size: int = 4,
        skip_first_n_tokens: int = 50,
        layer_indices: List[int] | None = None,
    ) -> np.ndarray:
        """Return array of shape (n_texts, n_stored_layers, hidden_dim).

        `layer_indices` selects which absolute decoder layers to capture
        (default: all 0..n_layers-1). The output's axis-1 is ordered to match
        `layer_indices`, so a single-layer request yields shape (n_texts, 1, H).
        """
        n_texts = len(texts)
        if n_texts == 0:
            raise ValueError("ActivationExtractor.extract received no texts.")
        if n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {n_layers}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}.")
        if skip_first_n_tokens < 0:
            raise ValueError(f"skip_first_n_tokens must be >= 0, got {skip_first_n_tokens}.")
        if layer_indices is None:
            layer_indices = list(range(n_layers))
        else:
            layer_indices = [int(i) for i in layer_indices]
            if not layer_indices:
                raise ValueError("layer_indices must be non-empty when provided.")
            if any(i < 0 or i >= n_layers for i in layer_indices):
                raise ValueError(
                    f"layer_indices {layer_indices} out of range for n_layers={n_layers}."
                )
        n_store = len(layer_indices)

        hidden_dim = get_hidden_size(model)
        out = np.zeros((n_texts, n_store, hidden_dim), dtype=np.float32)

        for start in tqdm(range(0, n_texts, batch_size), desc="activations"):
            end = min(start + batch_size, n_texts)
            batch_texts = [strip_reasoning_blocks(t) for t in texts[start:end]]

            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
            )
            input_device = get_model_input_device(model)
            input_ids = enc["input_ids"].to(input_device)
            attention_mask = enc["attention_mask"].to(input_device)
            # CPU copy of attention mask for Python-side indexing.
            attn_cpu = enc["attention_mask"].cpu().numpy().astype(bool)

            # sink[slot] holds one tensor per forward pass (we do one here).
            sink: List[List[torch.Tensor]] = [[] for _ in range(n_store)]
            handles = self._register_hooks(model, layer_indices, sink)
            try:
                with torch.inference_mode():
                    model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            finally:
                self._remove_hooks(handles)
            self._validate_batch_captures(
                sink,
                expected_batch=end - start,
                expected_seq_len=int(input_ids.shape[1]),
                hidden_dim=hidden_dim,
                batch_start=start,
            )

            # For each text in the batch, mean-pool over valid tokens after skipping
            # the first `skip_first_n_tokens` valid positions.
            for b_idx in range(end - start):
                valid_mask = attn_cpu[b_idx]
                valid_positions = np.where(valid_mask)[0]
                if len(valid_positions) <= skip_first_n_tokens:
                    # Fall back to all valid tokens when the text is too short.
                    keep_positions = valid_positions
                else:
                    keep_positions = valid_positions[skip_first_n_tokens:]
                if len(keep_positions) == 0:
                    raise ActivationQualityError(
                        f"Activation quality check failed for row {start + b_idx}: "
                        "tokenizer produced no valid tokens to pool."
                    )
                for slot in range(n_store):
                    hidden = sink[slot][0]  # (batch, seq_len, hidden)
                    token_vectors = hidden[b_idx, keep_positions, :].numpy()
                    out[start + b_idx, slot] = token_vectors.mean(axis=0)
                self._validate_pooled_activation(out[start + b_idx], row_idx=start + b_idx)

            # Release CPU refs before next batch.
            del sink

        return out
