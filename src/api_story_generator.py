"""Generate emotional-story datasets via the NVIDIA NIM chat-completions API.

Replaces the local-GPU `StoryGenerator` path for step 01. Concurrent HTTPS calls
take the place of batched `model.generate`; everything else (prompt formatting,
validity/retry rules, resume semantics, JSONL persistence, row IDs) mirrors
`StoryGenerator` so downstream activation/vector scripts read identical files.

Auth: reads NVAPI_KEY from the environment. Endpoint defaults to
https://integrate.api.nvidia.com/v1/chat/completions.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from .story_generator import StoryGenerator
from .text_utils import contains_standalone_phrase, strip_reasoning_blocks

logger = logging.getLogger(__name__)


@dataclass
class ApiStoryGenConfig:
    stories_per_topic: int = 5
    max_tokens: int = 1024
    temperature: float = 0.8
    top_p: float = 0.9
    concurrency: int = 8
    regenerate_if_contains_emotion: bool = True
    min_story_chars: int = 50
    base_url: str = "https://integrate.api.nvidia.com/v1"
    model: str = "openai/gpt-oss-120b"
    request_timeout: float = 120.0
    max_retries: int = 5
    retry_backoff_seconds: float = 2.0
    # Global outgoing-request floor across all workers. 1.5s ⇒ 40 RPM, which is
    # the NIM free-tier ceiling. Concurrency still helps when individual requests
    # take longer than this interval (workers wait on responses in parallel).
    min_request_interval_seconds: float = 1.5


class ApiStoryGenerator:
    def __init__(
        self,
        config: ApiStoryGenConfig,
        language_cfg: dict,
        api_key: str | None = None,
        strip_reasoning: bool = True,
    ):
        self.config = config
        self.language_cfg = language_cfg
        self.strip_reasoning = bool(strip_reasoning)

        self._api_key = api_key or os.environ.get("NVAPI_KEY")
        if not self._api_key:
            raise RuntimeError(
                "NVAPI_KEY is not set; export it before running story generation."
            )

        self._story_instruction: str = language_cfg["story_instruction"]
        # Dedicated prompt for the "neutral" baseline class: emotionless stories
        # over the same topics. Optional; only needed if generating emotion="neutral".
        self._neutral_instruction = language_cfg.get("neutral_story_instruction") or None
        self._system_prompt = language_cfg.get("system_prompt") or None
        self._echo_markers: tuple[str, ...] = tuple(language_cfg.get("echo_markers") or ())
        self._emotion_words: dict = dict(language_cfg.get("emotion_words") or {})

        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        # Size the connection pool to the worker count: all workers hit one NIM
        # host, so without this they share urllib3's default of 10 pooled
        # connections and pay a fresh TLS handshake per request once concurrency
        # exceeds 10.
        adapter = HTTPAdapter(
            pool_connections=config.concurrency,
            pool_maxsize=config.concurrency,
        )
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

        # Global rate-limit state: every outgoing request (incl. retries) claims
        # the next available timestamp under this lock, then sleeps outside it
        # so other workers can claim subsequent slots without serializing.
        self._rate_lock = threading.Lock()
        self._next_allowed_ts = 0.0

    # ----- prompt helpers -----

    def _emotion_word(self, emotion: str) -> str:
        word = self._emotion_words.get(emotion)
        if word is None:
            logger.warning(
                "No emotion_words entry for '%s' in language config; falling back to English label.",
                emotion,
            )
            return emotion
        return word

    def _build_messages(self, emotion: str, topic: str) -> List[dict]:
        if emotion == "neutral":
            if not self._neutral_instruction:
                raise ValueError(
                    "emotion='neutral' requested but this language has no "
                    "'neutral_story_instruction' in config/languages.yaml."
                )
            user_msg = self._neutral_instruction.format(topic=topic)
        else:
            emotion_word = self._emotion_word(emotion)
            user_msg = self._story_instruction.format(
                topic=topic, emotion=emotion, emotion_word=emotion_word,
            )
        messages: List[dict] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": user_msg})
        return messages

    def _strip_template_echo(self, text: str) -> str:
        if not self._echo_markers:
            return text
        earliest = len(text)
        for marker in self._echo_markers:
            idx = text.find(marker)
            if 0 <= idx < earliest:
                earliest = idx
        return text[:earliest]

    def _clean_generation(self, text: str) -> str:
        text = (text or "").strip()
        if self.strip_reasoning:
            text = strip_reasoning_blocks(text)
        text = self._strip_template_echo(text)
        return text.strip()

    def _valid(self, text: str, emotion: str) -> bool:
        if len(text) < self.config.min_story_chars:
            return False
        # The "do not name the emotion" check is meaningless for the neutral
        # baseline (there is no target emotion word to forbid).
        if emotion != "neutral" and self.config.regenerate_if_contains_emotion:
            word = self._emotion_word(emotion)
            if contains_standalone_phrase(text, word):
                return False
        return True

    # ----- API call -----

    def _acquire_rate_slot(self) -> None:
        """Claim the next allowed send timestamp, sleep outside the lock.

        Retries count toward the global rate budget too — every outgoing send
        goes through here, so the 1.5s interval is enforced for retries as
        well as fresh requests.
        """
        interval = float(self.config.min_request_interval_seconds)
        if interval <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed_ts)
            self._next_allowed_ts = scheduled + interval
        wait = scheduled - time.monotonic()
        if wait > 0:
            time.sleep(wait)

    def _post_one(self, messages: List[dict]) -> str:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": float(self.config.temperature),
            "top_p": float(self.config.top_p),
            "max_tokens": int(self.config.max_tokens),
            "stream": False,
        }
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        last_err: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                self._acquire_rate_slot()
                r = self._session.post(url, json=payload, timeout=self.config.request_timeout)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(
                        f"HTTP {r.status_code}: {r.text[:300]}", response=r,
                    )
                r.raise_for_status()
                data = r.json()
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError(f"Unexpected content type in NIM response: {type(content)}")
                return content
            except (requests.RequestException, KeyError, ValueError) as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    # Exponential backoff with a small jitter — keeps concurrent
                    # workers from re-hitting a rate-limited endpoint in lockstep.
                    sleep_for = self.config.retry_backoff_seconds * (2 ** (attempt - 1))
                    sleep_for += random.uniform(0, sleep_for * 0.25)
                    logger.warning(
                        "NIM API attempt %d/%d failed: %s: %s — retry in %.1fs",
                        attempt, self.config.max_retries,
                        type(exc).__name__, exc, sleep_for,
                    )
                    time.sleep(sleep_for)
                else:
                    logger.error(
                        "NIM API attempt %d/%d failed: %s: %s — giving up.",
                        attempt, self.config.max_retries,
                        type(exc).__name__, exc,
                    )
        raise RuntimeError(f"NIM API failed after {self.config.max_retries} attempts: {last_err}")

    def _run_job(self, job: tuple) -> dict | None:
        """Generate one story end-to-end on a pool worker.

        Posts the request, cleans the output, validates it, and makes one
        regeneration attempt if invalid (mirrors the old per-batch retry pass).
        Returns the JSONL row, or None if the story could not be produced.

        Never raises: a job that exhausts network retries is logged and
        skipped so one dead request can't abort a multi-hour run — ``resume``
        picks it up on the next invocation.
        """
        emotion, topic, repeat = job
        messages = self._build_messages(emotion, topic)
        try:
            text = self._clean_generation(self._post_one(messages))
            if not self._valid(text, emotion):
                # temperature > 0 makes a fresh sample likely to differ.
                text = self._clean_generation(self._post_one(messages))
        except RuntimeError as exc:
            logger.error("Giving up on %s / %s / %d: %s", emotion, topic, repeat, exc)
            return None
        if not self._valid(text, emotion):
            logger.debug("Skipping invalid story for %s / %s / %d", emotion, topic, repeat)
            return None
        return {
            "id": StoryGenerator._story_id(emotion, topic, repeat),
            "emotion": emotion,
            "topic": topic,
            "repeat": int(repeat),
            "text": text,
        }

    # ----- top-level orchestration -----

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
            existing_rows = StoryGenerator._load_jsonl(save_path)
            logger.info(
                "Resuming: found %d existing story rows in %s",
                len(existing_rows), save_path,
            )
        elif resume:
            legacy_path = os.path.splitext(save_path)[0] + ".json"
            if os.path.exists(legacy_path):
                existing_rows = StoryGenerator._load_legacy_json(legacy_path)
                StoryGenerator._append_jsonl(save_path, existing_rows)
                logger.info(
                    "Migrated %d legacy story rows from %s to %s for resume.",
                    len(existing_rows), legacy_path, save_path,
                )
        else:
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
            "Generating %d / %d story rows via NIM (resume=%s, concurrency=%d).",
            len(jobs_todo), total_jobs, resume, self.config.concurrency,
        )

        generated_rows: List[dict] = []
        skipped = 0
        # Rolling thread pool: each worker pulls the next job the instant it
        # finishes, so a slow request never stalls the others. (The old
        # per-batch pool.map blocked on the slowest of `concurrency` jobs, so
        # one 120s timeout froze the whole batch.) Rows are appended to disk in
        # small flushes as they complete, so a crash loses at most `flush_every`
        # rows and `resume` continues cleanly.
        write_buffer: List[dict] = []
        flush_every = max(16, self.config.concurrency)

        def _flush() -> None:
            if write_buffer:
                StoryGenerator._append_jsonl(save_path, write_buffer)
                generated_rows.extend(write_buffer)
                write_buffer.clear()

        with ThreadPoolExecutor(max_workers=self.config.concurrency) as pool:
            future_to_job = {pool.submit(self._run_job, job): job for job in jobs_todo}
            iterator = tqdm(
                as_completed(future_to_job), total=len(jobs_todo), desc="stories (api)"
            )
            for future in iterator:
                row = future.result()  # _run_job never raises
                if row is None:
                    skipped += 1
                else:
                    write_buffer.append(row)
                    if len(write_buffer) >= flush_every:
                        _flush()
                iterator.set_postfix(
                    generated=len(generated_rows) + len(write_buffer), skipped=skipped
                )
        _flush()

        all_rows = existing_rows + generated_rows if resume else generated_rows
        results: Dict[str, List[dict]] = {}
        for row in all_rows:
            emotion = str(row.get("emotion", ""))
            if not emotion:
                continue
            results.setdefault(emotion, []).append(row)
        logger.info(
            "Finished API story generation: generated %d new rows (%d skipped), "
            "total rows now %d.",
            len(generated_rows), skipped, len(all_rows),
        )
        return results
