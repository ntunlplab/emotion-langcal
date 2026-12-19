# CODE REVIEW: PASSED - 2026-04-21
# Verified: Categories 2 (multi-GPU), 4 (data pipeline), 6 (file I/O)
"""Generate emotional-story datasets via batched chat-template generation."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List

import torch
from tqdm import tqdm
from .common import supports_chat_template
from .model_loader import get_model_input_device
from .text_utils import contains_standalone_phrase, strip_reasoning_blocks

logger = logging.getLogger(__name__)


@dataclass
class StoryGenConfig:
    stories_per_topic: int = 5
    max_new_tokens: int | None = None
    temperature: float = 0.8
    top_p: float = 0.9
    batch_size: int = 8
    regenerate_if_contains_emotion: bool = True
    min_story_chars: int = 50


class StoryGenerator:
    def __init__(
        self,
        model,
        tokenizer,
        config: StoryGenConfig,
        language_cfg: dict,
        use_chat_template: bool = True,
        chat_template_kwargs: dict | None = None,
        strip_reasoning: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.language_cfg = language_cfg
        self.use_chat_template = use_chat_template
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.strip_reasoning = bool(strip_reasoning)

        self._story_instruction: str = language_cfg["story_instruction"]
        self._system_prompt = language_cfg.get("system_prompt") or None
        self._base_suffix: str = language_cfg.get("base_prompt_suffix", "")
        self._echo_markers: tuple[str, ...] = tuple(language_cfg.get("echo_markers") or ())
        self._emotion_words: dict = dict(language_cfg.get("emotion_words") or {})

    # ----- helpers -----

    def _emotion_word(self, emotion: str) -> str:
        word = self._emotion_words.get(emotion)
        if word is None:
            logger.warning(
                "No emotion_words entry for '%s' in language config; falling back to English label.",
                emotion,
            )
            return emotion
        return word

    def _format_prompt(self, emotion: str, topic: str) -> str:
        emotion_word = self._emotion_word(emotion)
        user_msg = self._story_instruction.format(
            topic=topic,
            emotion=emotion,
            emotion_word=emotion_word,
        )
        if self.use_chat_template and supports_chat_template(self.tokenizer):
            messages = []
            if self._system_prompt:
                messages.append({"role": "system", "content": self._system_prompt})
            messages.append({"role": "user", "content": user_msg})
            kwargs = dict(self.chat_template_kwargs)
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except TypeError:
                if not kwargs:
                    raise
                logger.debug(
                    "Tokenizer rejected chat_template_kwargs=%s; retrying without them.",
                    kwargs,
                    exc_info=True,
                )
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        if self.use_chat_template:
            # Some local checkpoints (notably Gemma 4 / Ministral 3 tokenizers)
            # may not expose a HF chat_template even for chat/reasoning variants.
            # "User:" / "Assistant:" are role markers recognised by chat-trained
            # models regardless of natural language.
            return f"User: {user_msg}\n\nAssistant:\n"
        # Base (non-instruct) model: plain prefix in the target language.
        return user_msg + self._base_suffix

    def _strip_template_echo(self, text: str) -> str:
        if not self._echo_markers:
            return text
        earliest = len(text)
        for marker in self._echo_markers:
            idx = text.find(marker)
            if idx != -1 and idx < earliest:
                earliest = idx
        return text[:earliest]

    def _clean_generation(self, text: str) -> str:
        text = text.strip()
        if self.strip_reasoning:
            text = strip_reasoning_blocks(text)
        text = self._strip_template_echo(text)
        return text.strip()

    def _model_context_length(self) -> int | None:
        config = getattr(self.model, "config", None)
        for attr in ("max_position_embeddings", "n_positions", "seq_length"):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                return value

        value = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(value, int) and 0 < value < 1_000_000_000:
            return value
        return None

    def _generate_batch(self, prompts: List[str]) -> List[str]:
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        )
        input_device = get_model_input_device(self.model)
        input_ids = enc["input_ids"].to(input_device)
        attention_mask = enc["attention_mask"].to(input_device)

        generate_kwargs = {}
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None:
            generation_config = deepcopy(generation_config)
            generation_config.max_new_tokens = None
            generate_kwargs["generation_config"] = generation_config

        if self.config.max_new_tokens is None:
            context_length = self._model_context_length()
            if context_length is not None:
                # HF generate() otherwise falls back to generation_config.max_length
                # (often 20). Use the model window as the only length boundary.
                generate_kwargs["max_length"] = context_length
        else:
            # Ministral 3 checkpoints ship a generation_config max_length=262144.
            # Use a batch-local max_length so HF does not warn on every generate
            # call about max_new_tokens taking precedence over checkpoint defaults.
            generate_kwargs["max_length"] = input_ids.shape[1] + int(self.config.max_new_tokens)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **generate_kwargs,
            )
        # Slice off the prompt tokens using input_ids length.
        new_tokens = out[:, input_ids.shape[1]:]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [self._clean_generation(t) for t in texts]

    def _valid(self, text: str, emotion: str) -> bool:
        if len(text) < self.config.min_story_chars:
            return False
        if self.config.regenerate_if_contains_emotion:
            word = self._emotion_word(emotion)
            if contains_standalone_phrase(text, word):
                return False
        return True

    @staticmethod
    def _topic_slug(topic: str) -> str:
        slug = re.sub(r"[^0-9A-Za-z]+", "_", topic.strip().lower()).strip("_")
        return slug[:80] or "topic"

    @classmethod
    def _story_id(cls, emotion: str, topic: str, repeat: int) -> str:
        return f"{emotion}_{cls._topic_slug(topic)}_{int(repeat):04d}"

    @staticmethod
    def _load_jsonl(path: str) -> List[dict]:
        rows: List[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict):
                    raise ValueError(f"Row {line_no} in {path} is not a JSON object.")
                rows.append(row)
        return rows

    @staticmethod
    def _load_legacy_json(path: str) -> List[dict]:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"Legacy story JSON must be an emotion->rows object: {path}")

        rows: List[dict] = []
        for emotion, items in payload.items():
            if not isinstance(items, list):
                continue
            topic_counts: dict[str, int] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                topic = str(item.get("topic", "unknown"))
                repeat = topic_counts.get(topic, 0)
                topic_counts[topic] = repeat + 1
                text = str(item.get("text", ""))
                rows.append(
                    {
                        "id": StoryGenerator._story_id(str(emotion), topic, repeat),
                        "emotion": str(emotion),
                        "topic": topic,
                        "repeat": int(repeat),
                        "text": text,
                    }
                )
        return rows

    @staticmethod
    def _append_jsonl(path: str, rows: List[dict]) -> None:
        if not rows:
            return
        with open(path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # ----- public API -----

    def generate_dataset(
        self,
        emotions: List[str],
        topics: List[str],
        stories_per_topic: int,
        save_path: str,
        resume: bool = True,
    ) -> Dict[str, List[dict]]:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        existing_rows: List[dict] = []
        if resume and os.path.exists(save_path):
            existing_rows = self._load_jsonl(save_path)
            logger.info(
                "Resuming: found %d existing story rows in %s",
                len(existing_rows), save_path,
            )
        elif resume:
            legacy_path = os.path.splitext(save_path)[0] + ".json"
            if os.path.exists(legacy_path):
                existing_rows = self._load_legacy_json(legacy_path)
                self._append_jsonl(save_path, existing_rows)
                logger.info(
                    "Migrated %d legacy story rows from %s to %s for resume.",
                    len(existing_rows), legacy_path, save_path,
                )
        else:
            # Match the old --no-resume behavior: start a fresh output file.
            with open(save_path, "w", encoding="utf-8"):
                pass

        existing_keys = {
            (
                str(row.get("emotion", "")),
                str(row.get("topic", "")),
                int(row.get("repeat", 0)),
            )
            for row in existing_rows
            if row.get("emotion") is not None and row.get("topic") is not None
        }
        total_jobs = len(emotions) * len(topics) * int(stories_per_topic)
        jobs_todo = [
            (emotion, topic, repeat)
            for emotion in emotions
            for topic in topics
            for repeat in range(stories_per_topic)
            if not resume or (emotion, topic, repeat) not in existing_keys
        ]
        logger.info(
            "Generating %d / %d story rows (resume=%s).",
            len(jobs_todo), total_jobs, resume,
        )

        t0 = time.time()
        generated_rows: List[dict] = []
        iterator = tqdm(
            range(0, len(jobs_todo), self.config.batch_size),
            desc="stories",
        )
        for start in iterator:
            batch_jobs = jobs_todo[start:start + self.config.batch_size]
            prompts = [self._format_prompt(emotion, topic) for emotion, topic, _repeat in batch_jobs]
            texts = self._generate_batch(prompts)

            # Retry invalid outputs once.
            retry_idx = [
                i for i, text in enumerate(texts)
                if not self._valid(text, batch_jobs[i][0])
            ]
            if retry_idx:
                retry_prompts = [prompts[i] for i in retry_idx]
                retry_texts = self._generate_batch(retry_prompts)
                for i, new_t in zip(retry_idx, retry_texts):
                    texts[i] = new_t

            batch_rows: List[dict] = []
            for (emotion, topic, repeat), text in zip(batch_jobs, texts):
                if not self._valid(text, emotion):
                    logger.debug("Skipping invalid story for %s / %s / %d", emotion, topic, repeat)
                    continue
                row = {
                    "id": self._story_id(emotion, topic, repeat),
                    "emotion": emotion,
                    "topic": topic,
                    "repeat": int(repeat),
                    "text": text,
                }
                batch_rows.append(row)
                existing_keys.add((emotion, topic, int(repeat)))

            self._append_jsonl(save_path, batch_rows)
            generated_rows.extend(batch_rows)

            done = min(start + self.config.batch_size, len(jobs_todo))
            elapsed = time.time() - t0
            eta = (elapsed / done) * (len(jobs_todo) - done) if done > 0 else 0
            iterator.set_postfix(generated=len(generated_rows), eta_min=f"{eta / 60:.1f}")

        all_rows = existing_rows + generated_rows if resume else generated_rows
        results: Dict[str, List[dict]] = {}
        for row in all_rows:
            emotion = str(row.get("emotion", ""))
            if not emotion:
                continue
            results.setdefault(emotion, []).append(row)
        logger.info(
            "Finished story generation: generated %d new rows, total rows now %d.",
            len(generated_rows), len(all_rows),
        )
        return results
