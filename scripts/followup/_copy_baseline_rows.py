#!/usr/bin/env python3
"""Copy alpha=0 baseline generations from one 07 run directory into another.

Baseline rows are produced by ``generate_plain(do_sample=False)`` — greedy, no
hooks — so for a fixed (model, seed pool, n_prompts, max_new_tokens, dtype,
chat_tokenization) they are a pure function of ``prompt_idx``.  A gain sweep on
a fresh ``--run_tag`` therefore does not need to regenerate them: appending the
rows lets ``generate_all``'s resume key ``(target, prompt_idx, '_', 'baseline',
0.0, 0)`` skip the whole baseline pass (~11% of a run).

Guards before writing anything: the source must hold one non-duplicated
baseline row per ``prompt_idx`` in ``0..n_prompts-1`` whose ``seed_id`` matches
the seed pool file line-for-line, and the destination must not already contain
baseline rows for those indices.  Scoring fields are stripped so the copy looks
exactly like a freshly emitted generation row.

CPU only, no model.

    python scripts/followup/_copy_baseline_rows.py --language zh \
        --src_run_tag ec_procspan_loo_sp_both_L24_26_sem200_zh \
        --dst_run_tag ec_procspan_loo_sp_both_L24_26_sem200_gain2_0_zh
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from src.analysis_utils import analysis_dir
from src.common import resolve_model_id, setup_logging, short_model_tag

logger = logging.getLogger(__name__)

SCORE_FIELDS = ("p_vec", "pred", "p_target", "retention", "repetition")


def gen_path(model_tag: str, run_tag: str) -> Path:
    return analysis_dir(model_tag) / f"steering_generation_{run_tag}" / "generations.jsonl"


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    # split("\n"), not splitlines(): generations can contain U+2028/U+2029/U+0085.
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]


def seed_ids(seed_dir: Path, language: str, n_prompts: int) -> list:
    path = seed_dir / f"neutral_continuation_seeds_{language}.jsonl"
    if not path.exists():
        raise SystemExit(f"missing seed pool file: {path}")
    ids = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            ids.append(json.loads(line).get("id"))
    if len(ids) < n_prompts:
        raise SystemExit(f"{path} holds {len(ids)} seeds < --n_prompts {n_prompts}")
    return ids[:n_prompts]


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", required=True)
    p.add_argument("--src_run_tag", required=True)
    p.add_argument("--dst_run_tag", required=True)
    p.add_argument("--family", default="ministral")
    p.add_argument("--scale", default="large")
    p.add_argument("--variant", default="instruct")
    p.add_argument("--n_prompts", type=int, default=200)
    p.add_argument("--clean_seed_dir", default="data/steering_seeds_semantic200")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    model_tag = short_model_tag(resolve_model_id(args.scale, args.variant, args.family)["hf_id"])
    src_path = gen_path(model_tag, args.src_run_tag)
    dst_path = gen_path(model_tag, args.dst_run_tag)
    if src_path == dst_path:
        raise SystemExit("source and destination run tags are identical")

    src_rows = read_rows(src_path)
    if not src_rows:
        raise SystemExit(f"no source generations at {src_path}")
    baseline = {}
    for r in src_rows:
        if r.get("condition") != "baseline" or r.get("target") != args.language:
            continue
        idx = int(r["prompt_idx"])
        if idx in baseline:
            raise SystemExit(f"duplicate baseline row for prompt_idx={idx} in {src_path}")
        baseline[idx] = r
    missing = [i for i in range(args.n_prompts) if i not in baseline]
    if missing:
        raise SystemExit(f"{src_path} has no baseline for prompt_idx {missing[:5]}"
                         f"{'...' if len(missing) > 5 else ''} "
                         f"({len(baseline)}/{args.n_prompts} present) — source run is unfinished")

    ids = seed_ids(Path(args.clean_seed_dir), args.language, args.n_prompts)
    mismatched = [i for i in range(args.n_prompts) if baseline[i].get("seed_id") != ids[i]]
    if mismatched:
        raise SystemExit(f"seed_id mismatch at prompt_idx {mismatched[:5]} — the source run used "
                         f"a different seed pool or order; refusing to copy")

    dst_rows = read_rows(dst_path)
    already = {int(r["prompt_idx"]) for r in dst_rows
               if r.get("condition") == "baseline" and r.get("target") == args.language}
    todo = [i for i in range(args.n_prompts) if i not in already]
    if not todo:
        logger.info("[%s] destination already holds all %d baseline rows; nothing to do",
                    args.language, args.n_prompts)
        return

    empty = sum(1 for i in todo if not (baseline[i].get("text") or "").strip())
    logger.info("[%s] copying %d baseline rows (%d already present, %d with empty text) %s -> %s",
                args.language, len(todo), len(already), empty, src_path.parent.name,
                dst_path.parent.name)
    if args.dry_run:
        return

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "a", encoding="utf-8") as f:
        for i in todo:
            row = {k: v for k, v in baseline[i].items() if k not in SCORE_FIELDS}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("[%s] baseline copy done -> %s", args.language, dst_path)


if __name__ == "__main__":
    main()
