# CODE REVIEW: PASSED - 2026-04-21 (relative-scale path); PENDING - addend path (2026-06-22)
# Verified: Categories 1 (hooks), 2 (multi-GPU), 6 (file I/O)
# NOTE: steer_and_generate_vector / _register_addend_hooks (absolute-addend mode,
# added 2026-06-22 for §4 cross-lingual generation steering) are PENDING review.
# NOTE: _register_steering_hooks_by_layer / steer_and_generate_by_layer (per-layer
# own-vector norm-relative injection, added 2026-07-04) are PENDING review.
# NOTE: _register_setpoint_hooks_by_layer / steer_and_generate_setpoint (closed-loop
# projection-setpoint regulation, added 2026-07-05) are PENDING review.
# NOTE: _generate now decodes with skip_special_tokens=False + clean_generated_text
# (turn-boundary cut for Gemma-4 leaked-turn re-thinking, 2026-07-04) — PENDING.
"""Activation steering: add an emotion direction to the residual stream at chosen layers."""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Mapping, Tuple

import numpy as np
import torch
from .common import supports_chat_template
from .model_loader import find_decoder_layers, get_model_input_device
from .text_utils import clean_generated_text

logger = logging.getLogger(__name__)


STEERING_TEST_PROMPTS: List[str] = [
    "I just received the results of my work today.",
    "The project deadline is in three hours and things are not going well.",
    "A colleague asked me for help with a difficult problem.",
    "I made a significant mistake at work today.",
    "I was told that a decision I made led to a good outcome.",
    "Someone I care about is going through a hard time.",
    "I have been working on this task for a long time with no progress.",
    "Everything went smoothly today and I finished ahead of schedule.",
]


class EmotionSteerer:
    def __init__(
        self,
        model,
        tokenizer,
        target_layer: int,
        n_layers: int,
        chat_tokenization: str = "legacy",
        chat_template_kwargs: Mapping[str, object] | None = None,
    ):
        if chat_tokenization not in {"legacy", "native"}:
            raise ValueError(
                "chat_tokenization must be 'legacy' or 'native', "
                f"got {chat_tokenization!r}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.target_layer = int(target_layer)
        self.n_layers = int(n_layers)
        self.chat_tokenization = chat_tokenization
        # Reasoning models gate their thinking block through the chat template
        # (Qwen3: enable_thinking, default True). Left unset, <think>...</think>
        # would eat the continuation budget and then be scored by the probe and
        # sent to the judge as if it were the steered output. The value comes
        # from models.yaml `chat_template_kwargs`; families that don't declare
        # it get {} and the template behaves exactly as before.
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    def _default_steer_layers(self, layers_around_target: int = 1) -> List[int]:
        lo = max(0, self.target_layer - layers_around_target)
        hi = min(self.n_layers - 1, self.target_layer + layers_around_target)
        return list(range(lo, hi + 1))

    def _register_steering_hooks(
        self,
        steer_layers: List[int],
        direction_cpu: np.ndarray,  # unit vector
        steering_strength: float,
    ) -> List:
        """Install hooks that add (strength * mean_norm) * direction to output[0]."""
        handles = []
        decoder_layers, layer_path = find_decoder_layers(self.model)
        logger.debug("Registering steering hooks on %s", layer_path)

        # Keep a copy of the direction per target-device to avoid repeat transfers.
        device_cache: Dict[torch.device, Tuple[torch.Tensor, torch.dtype]] = {}

        def make_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                    rest = output[1:]
                else:
                    hidden = output
                    rest = ()

                dev = hidden.device
                dtype = hidden.dtype
                if dev not in device_cache or device_cache[dev][1] != dtype:
                    d_tensor = torch.as_tensor(direction_cpu, dtype=dtype, device=dev)
                    d_tensor = d_tensor / (d_tensor.norm() + 1e-8)
                    device_cache[dev] = (d_tensor, dtype)
                direction = device_cache[dev][0]

                # Mean L2 norm over batch * seq BEFORE adding the vector.
                residual_norm_mean = hidden.float().norm(dim=-1).mean()
                scale = float(steering_strength) * float(residual_norm_mean.item())
                addend = direction * scale
                hidden = hidden + addend.to(dtype)

                if rest:
                    return (hidden,) + rest
                return hidden
            return hook

        for idx in steer_layers:
            handles.append(decoder_layers[idx].register_forward_hook(make_hook(idx)))
        return handles

    def _register_addend_hooks(
        self,
        steer_layers: List[int],
        addend_cpu: np.ndarray,  # full vector to add as-is (already scaled)
    ) -> List:
        """Install hooks that add a FIXED vector (no renormalization, no
        residual-norm scaling) to output[0] at every position.

        Unlike `_register_steering_hooks`, the caller controls the exact
        magnitude: pass `alpha * S_e * unit_direction`. This keeps the addend in
        the same "natural emotion-shift" units as the 06 representation pilot and
        guarantees every control condition shares one magnitude (only direction
        differs), so the same-norm control is automatic.
        """
        handles = []
        decoder_layers, layer_path = find_decoder_layers(self.model)
        logger.debug("Registering addend hooks on %s", layer_path)
        device_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def make_hook(_layer_idx: int):
            def hook(_module, _inputs, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                    rest = output[1:]
                else:
                    hidden = output
                    rest = ()
                key = (hidden.device, hidden.dtype)
                if key not in device_cache:
                    device_cache[key] = torch.as_tensor(
                        addend_cpu, dtype=hidden.dtype, device=hidden.device
                    )
                hidden = hidden + device_cache[key]
                if rest:
                    return (hidden,) + rest
                return hidden
            return hook

        for idx in steer_layers:
            handles.append(decoder_layers[idx].register_forward_hook(make_hook(idx)))
        return handles

    def _register_steering_hooks_by_layer(
        self,
        dir_by_layer: Dict[int, np.ndarray],  # layer_idx -> unit vector for THAT layer
        steering_strength: float,
    ) -> List:
        """Per-layer variant of `_register_steering_hooks`: each layer adds
        `(strength * mean_norm_at_layer) * dir_by_layer[layer]`. Used for the
        per-layer own-vector steering experiment (inject each layer's OWN emotion
        direction, so the direction is native to that layer's geometry). Magnitude
        stays residual-norm-relative and per-layer, identical to the broadcast path."""
        handles = []
        decoder_layers, _ = find_decoder_layers(self.model)

        def make_hook(layer_idx: int):
            direction_cpu = np.asarray(dir_by_layer[layer_idx], dtype=np.float32)
            cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                rest = output[1:] if isinstance(output, tuple) else ()
                key = (hidden.device, hidden.dtype)
                if key not in cache:
                    d = torch.as_tensor(direction_cpu, dtype=hidden.dtype, device=hidden.device)
                    cache[key] = d / (d.norm() + 1e-8)
                residual_norm_mean = hidden.float().norm(dim=-1).mean()
                scale = float(steering_strength) * float(residual_norm_mean.item())
                hidden = hidden + (cache[key] * scale).to(hidden.dtype)
                return (hidden,) + rest if rest else hidden
            return hook

        for idx in dir_by_layer:
            handles.append(decoder_layers[idx].register_forward_hook(make_hook(idx)))
        return handles

    def steer_and_generate_by_layer(
        self,
        prompt: str,
        dir_by_layer: Dict[int, np.ndarray],
        steering_strength: float = 0.5,
        max_new_tokens: int = 120,
        do_sample: bool = False,
    ) -> str:
        """Generate with a PER-LAYER own-vector injection (norm-relative). Mirrors
        `steer_and_generate` but each layer uses its own emotion direction."""
        handles = self._register_steering_hooks_by_layer(dir_by_layer, steering_strength)
        try:
            return self._generate(prompt, max_new_tokens, do_sample)
        finally:
            self._remove_hooks(handles)

    def _register_setpoint_hooks_by_layer(
        self,
        dir_by_layer: Dict[int, np.ndarray],   # layer_idx -> unit vector for THAT layer
        rho_by_layer: Dict[int, float],        # layer_idx -> natural relative projection
        gain: float,
        prefill_only: bool = False,            # legacy alias for phase="prefill"
        phase: str | None = None,              # "both" | "prefill" | "decode"
    ) -> List:
        """Closed-loop (projection-SETPOINT) steering hooks, per layer.

        Open-loop hooks add a fixed amount; here each position is REGULATED toward
        the emotion's natural level on that layer's emotion axis:

            p    = h · v̂                (current projection of this position)
            tgt  = rho * ||h||          (natural relative projection × this norm)
            h'   = h + gain * (tgt - p) * v̂

        The push is (natural level − current level): state/layer/position-adaptive,
        norm-relative, and alpha-free — `rho` comes from the model's own activation
        statistics (scripts/_compute_layer_setpoints.py). gain=1 = full regulation,
        gain=0 = no-op (baseline).

        `phase` selects WHICH positions are regulated during generate: "prefill"
        touches only the prompt tokens (decode steps, seq_len==1 under KV cache,
        pass through), "decode" only the generated tokens (the prefill pass,
        seq_len>1, passes through), "both" (default) touches everything."""
        phase = phase or ("prefill" if prefill_only else "both")
        if phase not in ("both", "prefill", "decode"):
            raise ValueError(f"phase must be both|prefill|decode, got {phase!r}")
        handles = []
        decoder_layers, _ = find_decoder_layers(self.model)

        def make_hook(layer_idx: int):
            direction_cpu = np.asarray(dir_by_layer[layer_idx], dtype=np.float32)
            rho = float(rho_by_layer[layer_idx])
            cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                is_decode_step = hidden.shape[1] == 1   # seq=1 with KV cache
                if phase == "prefill" and is_decode_step:
                    return None
                if phase == "decode" and not is_decode_step:
                    return None
                rest = output[1:] if isinstance(output, tuple) else ()
                key = (hidden.device, hidden.dtype)
                if key not in cache:
                    d = torch.as_tensor(direction_cpu, dtype=torch.float32, device=hidden.device)
                    cache[key] = d / (d.norm() + 1e-8)
                v = cache[key]
                h32 = hidden.float()
                p = h32 @ v                                   # (batch, seq)
                tgt = rho * h32.norm(dim=-1)                  # (batch, seq)
                push = float(gain) * (tgt - p)                # (batch, seq)
                hidden = hidden + (push.unsqueeze(-1) * v).to(hidden.dtype)
                return (hidden,) + rest if rest else hidden
            return hook

        for idx in dir_by_layer:
            handles.append(decoder_layers[idx].register_forward_hook(make_hook(idx)))
        return handles

    def steer_and_generate_setpoint(
        self,
        prompt: str,
        dir_by_layer: Dict[int, np.ndarray],
        rho_by_layer: Dict[int, float],
        gain: float = 1.0,
        max_new_tokens: int = 120,
        do_sample: bool = False,
        prefill_only: bool = False,
        phase: str | None = None,
    ) -> str:
        """Generate under closed-loop setpoint regulation (see
        `_register_setpoint_hooks_by_layer`)."""
        handles = self._register_setpoint_hooks_by_layer(dir_by_layer, rho_by_layer, gain,
                                                         prefill_only=prefill_only, phase=phase)
        try:
            return self._generate(prompt, max_new_tokens, do_sample)
        finally:
            self._remove_hooks(handles)

    def steer_and_generate_vector(
        self,
        prompt: str,
        addend: np.ndarray,
        steer_layers: List[int] | None = None,
        max_new_tokens: int = 120,
        do_sample: bool = False,
    ) -> str:
        """Generate with a pre-scaled vector added to the residual stream.

        `addend` is added verbatim at each steer layer (the caller bakes in
        alpha * S_e * unit_direction). Use this for the §4 cross-lingual
        generation experiment; use `steer_and_generate` for residual-norm-relative
        steering.
        """
        if steer_layers is None:
            steer_layers = self._default_steer_layers(1)
        handles = self._register_addend_hooks(
            steer_layers=steer_layers,
            addend_cpu=np.asarray(addend, dtype=np.float32),
        )
        try:
            return self._generate(prompt, max_new_tokens, do_sample)
        finally:
            self._remove_hooks(handles)

    def generate_plain(self, prompt: str, max_new_tokens: int = 120, do_sample: bool = False) -> str:
        """Baseline generation with no steering hooks (alpha=0 control)."""
        return self._generate(prompt, max_new_tokens, do_sample)

    def _remove_hooks(self, handles: List) -> None:
        for h in handles:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                logger.warning("Failed to remove steering hook.", exc_info=True)

    def _encode_prompt(self, prompt: str) -> Mapping[str, torch.Tensor]:
        """Encode one generation prompt using the selected chat-tokenization path.

        ``legacy`` intentionally preserves the original render-to-text followed
        by tokenizer-call behavior. ``native`` lets the chat backend construct
        control-token IDs directly, avoiding a second interpretation of the
        rendered special-token text.
        """
        has_chat_template = supports_chat_template(self.tokenizer)
        messages = [{"role": "user", "content": prompt}]
        if self.chat_tokenization == "native":
            if not has_chat_template:
                raise ValueError(
                    "native chat tokenization requires a tokenizer with a usable chat template"
                )
            encoded = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                truncation=True,
                max_length=1024,
                **self.chat_template_kwargs,
            )
            if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
                raise TypeError(
                    "native apply_chat_template must return a mapping containing input_ids"
                )
            if "attention_mask" not in encoded:
                encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
            return encoded

        # Legacy/default path: keep the exact historical two-step behavior.
        if has_chat_template:
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self.chat_template_kwargs,
            )
        else:
            formatted = prompt
        return self.tokenizer(
            formatted, return_tensors="pt", truncation=True, max_length=1024
        )

    def _generate(self, prompt: str, max_new_tokens: int, do_sample: bool) -> str:
        enc = self._encode_prompt(prompt)
        input_device = get_model_input_device(self.model)
        input_ids = enc["input_ids"].to(input_device)
        attention_mask = enc["attention_mask"].to(input_device)

        # Avoid checkpoint generation_config max_length defaults (Ministral 3
        # uses 262144) colliding with max_new_tokens on every generate call.
        max_length = input_ids.shape[1] + int(max_new_tokens)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                do_sample=do_sample,
                temperature=0.7 if do_sample else 1.0,
                top_p=0.9 if do_sample else 1.0,
                # Defensive against steering-induced mode collapse: discourage
                # repeating the same token / trigram greedily when the residual
                # has been pushed out-of-distribution.
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[:, input_ids.shape[1]:]
        # Decode KEEPING special tokens so the turn boundary is visible: Gemma 4
        # can run past its answer into a new turn and leak a re-thinking block.
        # clean_generated_text cuts at that boundary, strips reasoning channels,
        # then removes leftover special tokens.
        raw = self.tokenizer.decode(new_tokens[0], skip_special_tokens=False)
        return clean_generated_text(raw, self.tokenizer.all_special_tokens)

    def steer_and_generate(
        self,
        prompt: str,
        emotion_vector: np.ndarray,
        steering_strength: float = 0.5,
        steer_layers: List[int] | None = None,
        max_new_tokens: int = 120,
        do_sample: bool = False,
    ) -> str:
        if steer_layers is None:
            steer_layers = self._default_steer_layers(1)
        direction = emotion_vector.astype(np.float32)
        direction = direction / (np.linalg.norm(direction) + 1e-8)

        handles = self._register_steering_hooks(
            steer_layers=steer_layers,
            direction_cpu=direction,
            steering_strength=steering_strength,
        )
        try:
            return self._generate(prompt, max_new_tokens, do_sample)
        finally:
            self._remove_hooks(handles)

    def run_steering_experiment(
        self,
        test_prompts: List[str],
        emotion_vectors: Dict[str, np.ndarray],
        emotions_to_test: List[str],
        output_path: str,
        steering_strength: float = 0.5,
        steer_layers: List[int] | None = None,
        max_new_tokens: int = 120,
    ) -> List[dict]:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if steer_layers is None:
            steer_layers = self._default_steer_layers(1)

        results: List[dict] = []
        for prompt in test_prompts:
            record = {
                "prompt": prompt,
                "baseline": self._generate(prompt, max_new_tokens, do_sample=False),
                "steered": {},
                "reverse_steered": {},
            }
            for e in emotions_to_test:
                if e not in emotion_vectors:
                    logger.warning("Emotion '%s' not found in vector set; skipping", e)
                    continue
                vec = emotion_vectors[e]
                record["steered"][e] = self.steer_and_generate(
                    prompt, vec,
                    steering_strength=+steering_strength,
                    steer_layers=steer_layers,
                    max_new_tokens=max_new_tokens,
                )
                record["reverse_steered"][e] = self.steer_and_generate(
                    prompt, vec,
                    steering_strength=-steering_strength,
                    steer_layers=steer_layers,
                    max_new_tokens=max_new_tokens,
                )
            results.append(record)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Saved steering results to %s", output_path)
        return results
