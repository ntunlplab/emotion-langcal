#!/usr/bin/env python
"""Generate emotional stories via the NVIDIA NIM chat API (build.nvidia.com).

Stories share a single per-language file, regardless of which local model will
later extract activations from them (the tree follows EMOTION_OUTPUTS_DIR):

    outputs/<language>/stories/stories.jsonl

Emotional stories and the neutral narratives (--emotions neutral) are appended to
the same file; scripts/01_split_stories.py then writes the emotion-only splits, the
splits including neutral, and neutral_narratives.jsonl.

Auth: export NVAPI_KEY before running. API model/URL/concurrency are read from
the ``api:`` block in config/models.yaml; flags below override per-run.

Usage:
    NVAPI_KEY=... python scripts/01_generate_stories.py --language en --emotions core20 --api_model google/gemma-4-31b-it
    NVAPI_KEY=... python scripts/01_generate_stories.py --language en --emotions neutral --api_model google/gemma-4-31b-it
    NVAPI_KEY=... python scripts/01_generate_stories.py --language zh --emotions extended60
    NVAPI_KEY=... python scripts/01_generate_stories.py --language ko --concurrency 16

Args:
    --language       Any language configured in config/languages.yaml (default: en)
    --emotions       core20, core20_neutral, extended60, or comma list such as neutral (default: core20)
    --resume         Skip already-generated (emotion, topic, repeat) rows (default: True)
    --concurrency    In-flight HTTPS calls (default: api.concurrency in models.yaml)
    --max_tokens     Per-completion token cap (default: api.max_tokens)
    --api_model      Override NIM model id (default: api.model, openai/gpt-oss-120b; the main
                     stimuli were written by google/gemma-4-31b-it)
    --stories_per_topic  Override generation.stories_per_topic (5; the GPT-OSS source tree
                     of scripts/import_gpt_stories.py uses 10)
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import logging

from src.api_story_generator import ApiStoryGenConfig, ApiStoryGenerator
from src import PROJECT_ROOT
from src.common import (
    SUPPORTED_LANGUAGES,
    load_models_config,
    load_topics,
    read_text_lines,
    resolve_emotions,
    resolve_language_cfg,
    set_seed,
    setup_logging,
    stories_path,
)

logger = logging.getLogger("scripts.01_generate_stories")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", default="en", choices=list(SUPPORTED_LANGUAGES),
                   help="Language for stories/topics/output paths (default: en)")
    p.add_argument(
        "--emotions",
        default="core20",
        help="Emotion set name (core20, core20_neutral, extended60) or comma-separated list, e.g. neutral.",
    )
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="Skip already-generated (emotion, topic, repeat) JSONL rows (default: True)")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Override api.concurrency (in-flight HTTPS calls).")
    p.add_argument("--max_tokens", type=int, default=None,
                   help="Override api.max_tokens (per-completion length cap).")
    p.add_argument("--api_model", default=None,
                   help="Override api.model (default from models.yaml, e.g. openai/gpt-oss-120b).")
    p.add_argument("--min_request_interval", type=float, default=None,
                   help="Override api.min_request_interval_seconds (global send-rate floor). "
                        "Raise it for accounts with a tighter NIM rate limit, e.g. 4.0 => 15 RPM.")
    p.add_argument("--stories_per_topic", type=int, default=None,
                   help="Override generation.stories_per_topic. outputs/ uses 5 (the config "
                        "default); the GPT-OSS source tree for import_gpt_stories.py uses 10.")
    p.add_argument("--topics_file", default=None,
                   help="Override the language's topic list (config/languages.yaml topics_file). "
                        "The GPT-OSS zh and ko corpora used data/topics_<lang>.gptoss.txt, "
                        "translations of the English list.")
    return p.parse_args()


def main() -> None:
    setup_logging()
    set_seed(42)
    args = parse_args()

    cfg = load_models_config()
    api_cfg = cfg.get("api") or {}
    gen_cfg = cfg["generation"]
    language_cfg = resolve_language_cfg(args.language)

    emotions = resolve_emotions(args.emotions)
    if args.topics_file:
        topics_all = read_text_lines(PROJECT_ROOT / args.topics_file)
    else:
        topics_all = load_topics(args.language)
    n_topics = int(gen_cfg.get("n_topics", len(topics_all)))
    topics = topics_all[:n_topics]

    concurrency = int(args.concurrency if args.concurrency is not None
                      else api_cfg.get("concurrency", 8))
    max_tokens = int(args.max_tokens if args.max_tokens is not None
                     else api_cfg.get("max_tokens", 1024))
    model_id = args.api_model or api_cfg.get("model", "openai/gpt-oss-120b")
    base_url = api_cfg.get("base_url", "https://integrate.api.nvidia.com/v1")
    min_request_interval = float(
        args.min_request_interval if args.min_request_interval is not None
        else api_cfg.get("min_request_interval_seconds", 1.5)
    )
    stories_per_topic = int(args.stories_per_topic if args.stories_per_topic is not None
                            else gen_cfg["stories_per_topic"])

    logger.info(
        "API config: model=%s base_url=%s language=%s emotions=%s n_topics=%d "
        "stories_per_topic=%d concurrency=%d max_tokens=%d min_interval=%.2fs (~%.0f RPM)",
        model_id, base_url, args.language, args.emotions, n_topics,
        stories_per_topic, concurrency, max_tokens,
        min_request_interval, (60.0 / min_request_interval if min_request_interval > 0 else 0),
    )

    api_story_cfg = ApiStoryGenConfig(
        stories_per_topic=stories_per_topic,
        max_tokens=max_tokens,
        temperature=float(gen_cfg["temperature"]),
        top_p=float(gen_cfg["top_p"]),
        concurrency=concurrency,
        base_url=base_url,
        model=model_id,
        request_timeout=float(api_cfg.get("timeout_seconds", 120)),
        max_retries=int(api_cfg.get("max_retries", 5)),
        retry_backoff_seconds=float(api_cfg.get("retry_backoff_seconds", 2.0)),
        min_request_interval_seconds=min_request_interval,
    )
    generator = ApiStoryGenerator(config=api_story_cfg, language_cfg=language_cfg)

    out_path = str(stories_path(args.language))
    generator.generate_dataset(
        emotions=emotions,
        topics=topics,
        stories_per_topic=api_story_cfg.stories_per_topic,
        save_path=out_path,
        resume=args.resume,
    )
    logger.info("Stories saved to %s", out_path)


if __name__ == "__main__":
    main()
