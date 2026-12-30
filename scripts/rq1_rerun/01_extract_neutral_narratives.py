#!/usr/bin/env python3
"""RQ1 rerun, step 1: extract the topic-matched neutral narratives of every language for
one model, loading the model once.

For each language with emotional activations in the current tree (EMOTION_OUTPUTS_DIR,
default outputs/), reads <tree>/<lang>/stories/neutral_narratives.jsonl (written by 01_split_stories.py), drops
only the first N^neu tokens (config/languages.yaml neutral_skip_tokens, 3 to 5), mean-pools
every layer, and writes, next to the emotional activations,

    activations.neutralnarr.npy   labels/ids/texts/metadata.neutralnarr.json

with the same extractor, dtype default, max sequence length, and file layout as
scripts/02_extract_activations.py (whose save routine is reused). Languages whose output
already exists and loads are skipped, so a crashed worker can be rerun.

    python scripts/rq1_rerun/01_extract_neutral_narratives.py --family qwen3 --scale 8b
    EMOTION_OUTPUTS_DIR=outputs_gpt python scripts/rq1_rerun/01_extract_neutral_narratives.py \
        --family gemma --scale e4b --languages en
"""
import argparse
import importlib.util
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _bootstrap  # noqa: F401,E402

from src.activation_extractor import ActivationExtractor  # noqa: E402
from src.common import (activations_dir, is_npy_file_valid, load_models_config,  # noqa: E402
                        resolve_language_cfg, resolve_model_id, set_seed, setup_logging)
from src import OUTPUTS_DIR  # noqa: E402
from src.model_loader import ModelLoader, resolve_model_dtype  # noqa: E402

spec = importlib.util.spec_from_file_location("extract02", HERE.parent / "02_extract_activations.py")
E02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E02)

LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
SUFFIX = "neutralnarr"
logger = logging.getLogger("rq1_neutral")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--family", required=True)
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", default="instruct")
    p.add_argument("--languages", nargs="+", default=LANGS)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--model_dtype", default=None, choices=["bfloat16", "float16"])
    a = p.parse_args()
    setup_logging()
    set_seed(42)
    cfg = load_models_config()
    scale_cfg = resolve_model_id(a.scale, a.variant, a.family)
    model_id = scale_cfg["hf_id"]
    todo = []
    for lang in a.languages:
        out_dir = activations_dir(model_id, lang)
        stories = Path(OUTPUTS_DIR) / lang / "stories" / "neutral_narratives.jsonl"
        if not (out_dir / "activations.train.npy").exists():
            logger.info("[%s] no emotional activations in %s, skipping", lang, out_dir)
            continue
        if not stories.exists():
            raise SystemExit(
                f"[{lang}] missing {stories}. It is written by scripts/01_split_stories.py when "
                "stories.jsonl includes the neutral narratives (01_generate_stories.py --emotions "
                "neutral), or by scripts/import_gpt_stories.py for the GPT-OSS tree."
            )
        done = out_dir / f"activations.{SUFFIX}.npy"
        if done.exists() and is_npy_file_valid(done):
            logger.info("[%s] %s exists, skipping", lang, done.name)
            continue
        todo.append((lang, out_dir, stories))
    if not todo:
        print("nothing to do")
        return
    dtype = a.model_dtype or str(scale_cfg.get("dtype", "bfloat16"))
    model, tokenizer = ModelLoader(model_id=model_id, dtype=resolve_model_dtype(dtype),
                                   trust_remote_code=bool(scale_cfg.get("trust_remote_code", False))).load()
    n_layers = int(scale_cfg["n_layers"])
    extractor = ActivationExtractor(max_seq_length=int(cfg["extraction"]["max_seq_length"]))
    for lang, out_dir, stories in todo:
        skip = int(resolve_language_cfg(lang)["neutral_skip_tokens"])
        base = {"model_id": model_id, "family": a.family, "scale": a.scale, "variant": a.variant,
                "language": lang, "story_skip_first_n_tokens": skip, "model_dtype": dtype,
                "activation_suffix": SUFFIX, "outputs_root": str(OUTPUTS_DIR),
                "note": "topic-matched neutral narratives, pooled after the neutral offset N^neu"}
        path, n = E02.extract_and_save_split(
            split_tag=None, stories_file=stories, extractor=extractor, model=model, tokenizer=tokenizer,
            n_layers=n_layers, batch_size=a.batch_size, skip=skip, artifact_suffix=SUFFIX,
            out_dir=out_dir, limit_per_emotion=None, base_metadata=base)
        print(f"[{lang}] wrote {n} rows -> {path}", flush=True)


if __name__ == "__main__":
    main()
