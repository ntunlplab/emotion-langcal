#!/usr/bin/env python3
"""Re-judge steering generations with a second judge model (Appendix H.5).

The paper re-scores the twelve Qwen-3 8B LangCal runs with Nemotron-3 Ultra to check that
the steering results do not depend on the GPT-OSS-120B judge. This writes
judged_<model-slug>.jsonl next to the original judged.jsonl, which is left untouched.

Unlike `07_steering_causal.py --judge_only` this loads no vectors and rewrites no report:
it reads generations.scored.jsonl (or generations.jsonl, which is what the released
dataset ships) and calls the same src.steering_causal.run_judge (same prompt, parser,
retries and api config), once per distinct alpha so the setpoint arm's two gains are both
covered. Duplicate generation rows (left by resumed runs) collapse on _gen_key. Runs are
claimed with atomic mkdir under outputs/_rejudge_claims/<slug>/, so several processes can
share the queue. Verdicts that come back unparseable are retried in up to --repair_passes
extra passes. The endpoint is config/models.yaml `api.base_url`.

The paper's second-judge check (the twelve Qwen-3 8B LangCal runs; zh was only partly
re-judged and is left out):

    NVAPI_KEY=... python scripts/rejudge_steering.py --judge_model <provider>/nemotron-3-ultra-550b-a55b \
        --models Qwen3-8B --arms LangCal --langs ar,de,es,fr,it,ja,ko,nl,ps,pt,sw,yo
    # add --dry_run to list the runs and generation counts without calling the API
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.common import load_models_config  # noqa: E402
from src.steering_causal import _gen_key, generation_rows_path, run_judge  # noqa: E402
from steering_tables import ARMS, LANGS  # noqa: E402

EMOTIONS = ["happy", "loving", "sad", "angry"]
DEFAULT_MODELS = ["Qwen3-8B", "gemma-4-E4B-it", "Qwen2.5-7B-Instruct",
                  "Ministral-3-14B-Instruct-2512-BF16"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f.read().split("\n") if l.strip()]


def table_runs(model_tags, arms=None, langs=None):
    """Run directories the steering tables read: four arms x 13 languages (+ en2en).
    `arms` (names of steering_tables.ARMS, e.g. LangCal) and `langs` (target codes, en2en
    included) restrict the selection."""
    langs = list(langs) if langs else LANGS + ["en2en"]
    pats = [re.compile(rf"({pat})_({'|'.join(langs)})") for arm, _, pat, _ in ARMS
            if not arms or arm in arms]
    runs = []
    for tag in model_tags:
        for d in sorted(glob.glob(os.path.join(ROOT, "analysis", tag, "steering_generation_*"))):
            name = os.path.basename(d)[len("steering_generation_"):]
            if any(p.fullmatch(name) for p in pats):
                runs.append(d)
    return runs


def records_path(run_dir):
    """generations.scored.jsonl, else generations.jsonl (released dataset), else None."""
    p = generation_rows_path(run_dir)
    return str(p) if p is not None else None


def unique_records(path):
    """Generation rows deduplicated on _gen_key (first occurrence); [] if the file does
    not exist. `path` is a generations file or a run directory; for a directory the rows
    come from records_path()."""
    if path and os.path.isdir(path):
        path = records_path(path)
    if not path or not os.path.exists(path):
        return []
    seen, out = set(), []
    for r in read_jsonl(path):
        k = _gen_key(r)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def generation_complete(run_dir):
    """Every arm writes 100 baseline + 3x400 (actadd) or 100 + 4x400 (setpoint, two
    gains) rows. A run below that is still generating and must not be claimed. With
    generations.scored.jsonl absent, generations.jsonl is counted (released dataset)."""
    n = len(unique_records(run_dir))
    return n >= (1700 if "sp_both" in os.path.basename(run_dir) else 1300), n


def drop_failed(judged_path):
    """Remove rows without a verdict so the resumable judge retries them."""
    if not os.path.exists(judged_path):
        return 0
    rows = read_jsonl(judged_path)
    keep = [r for r in rows if r.get("j_emotion") is not None]
    if len(keep) < len(rows):
        tmp = judged_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, judged_path)
    return len(rows) - len(keep)


def judge_run(run_dir, slug, api_cfg, repair_passes):
    records = unique_records(run_dir)
    judged_path = os.path.join(run_dir, f"judged_{slug}.jsonl")
    conds = sorted({r["condition"] for r in records})
    alphas = sorted({float(r["alpha"]) for r in records if r["condition"] != "baseline"})
    emotions = EMOTIONS
    jo = os.path.join(run_dir, "judge_emotions.json")   # written by 07 --judge_emotions
    if os.path.exists(jo):
        with open(jo) as f:
            emotions = json.load(f)
    for p in range(1 + repair_passes):
        if p:
            n = drop_failed(judged_path)
            if not n:
                break
            print(f"    repair pass {p}: retrying {n} failed verdicts", flush=True)
        for a in alphas:
            run_judge(records, emotions, judged_path, judge_alpha=a,
                      judge_conditions=conds, api_cfg=api_cfg, resume=True)
    rows = read_jsonl(judged_path)
    bad = sum(r.get("j_emotion") is None for r in rows)
    return len(records), len(rows), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--judge_model", required=True)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma-separated model tags under analysis/")
    ap.add_argument("--arms", default=None,
                    help="comma-separated arms: Raw, Rotated, LangCal, closed_loop; default all")
    ap.add_argument("--langs", default=None,
                    help="comma-separated target languages (en2en for English to English); default all")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="in-flight requests (default: api.judge_concurrency)")
    ap.add_argument("--repair_passes", type=int, default=2)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    slug = args.judge_model.split("/")[-1]
    alias = {"closed_loop": "AdaCal", "closedloop": "AdaCal", "closed loop": "AdaCal"}
    arms = [alias.get(a.strip().lower(), a.strip()) for a in (args.arms or "").split(",") if a.strip()]
    known = [a for a, *_ in ARMS]
    if [a for a in arms if a not in known]:
        sys.exit(f"--arms must be among {known}")
    langs = [l for l in (args.langs or "").split(",") if l]
    runs = table_runs([m for m in args.models.split(",") if m], arms=arms, langs=langs)
    claims = os.path.join(ROOT, "outputs", "_rejudge_claims", slug)
    os.makedirs(claims, exist_ok=True)
    if args.dry_run:
        n = 0
        for d in runs:
            k = len(unique_records(d))
            n += k
            print(f"{os.path.relpath(d, ROOT)}  {k}")
        print(f"{len(runs)} runs, {n} generations")
        return

    if not os.environ.get("NVAPI_KEY"):
        sys.exit("set NVAPI_KEY")
    api_cfg = dict(load_models_config().get("api", {}))
    api_cfg["model"] = args.judge_model
    if args.concurrency:
        api_cfg["judge_concurrency"] = args.concurrency

    done_n = 0
    for d in runs:
        name = f"{os.path.basename(os.path.dirname(d))}__{os.path.basename(d)}"
        claim = os.path.join(claims, name)
        if os.path.isdir(claim):
            continue
        ok, n = generation_complete(d)
        if not ok:
            print(f"  skip {name}: generation incomplete ({n} rows)", flush=True)
            continue
        try:
            os.mkdir(claim)
        except FileExistsError:
            continue
        t = time.time()
        print(f"===== [{datetime.now():%F %T}] {name}", flush=True)
        try:
            want, got, bad = judge_run(d, slug, api_cfg, args.repair_passes)
        except Exception as exc:                       # noqa: BLE001 -- release the claim and move on
            print(f"  !! FAILED {name}: {exc}", flush=True)
            os.rmdir(claim)
            continue
        with open(os.path.join(claim, "info"), "w") as f:
            f.write(f"want={want} judged={got} unparsed={bad} "
                    f"minutes={(time.time() - t) / 60:.1f} done={datetime.now().isoformat()}\n")
        print(f"  done {got}/{want} judged, {bad} unparsed, {(time.time() - t) / 60:.1f} min", flush=True)
        done_n += 1
    print(f"===== {done_n} run(s) judged, queue empty", flush=True)


if __name__ == "__main__":
    main()
