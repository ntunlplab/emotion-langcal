#!/usr/bin/env python3
"""Pack the steering runs that still need a gpt-oss-120b verdict into a portable bundle.

openai/gpt-oss-120b left NVIDIA NIM on 2026-09-03, so missing verdicts are produced by
the same open-weights model self-hosted with vLLM on another machine (an H100 box that
does not share this filesystem). This writes a self-contained directory + tar.gz:

    judge_bundle_<n>/
      README.md            how to run it (for the person / agent on the other machine)
      judge_prompt.py      prompt + parser, extracted verbatim from src/steering_causal.py
      judge_gptoss.py      vLLM client reproducing the original NIM request
      calib_check.py       agreement gate against NIM-era verdicts
      inputs/<run_id>.jsonl          generations to judge (one file per run)
      calibration/<run_id>.jsonl     NIM-judged rows with reference verdicts (bundle 1 only)
      manifest.json        run_id -> run directory here, row counts

A run is included when its generation is complete and its judged.jsonl is missing, or
lacks a verdict (j_emotion) for some generation: rows whose earlier verdict failed count
as unjudged. Generations come from generations.scored.jsonl or, when that is absent,
generations.jsonl (the released dataset ships only the latter). Runs already packed are
recorded in outputs/_judge_bundles/sent.json and skipped next time, so packing again after
more generations finish yields only the new runs (--resend packs them again, e.g. to retry
verdicts that failed in an earlier bundle; a packed run is always judged in full). Bring results back with
scripts/import_judge_bundle.py.

    python scripts/pack_judge_bundle.py --dry_run
    python scripts/pack_judge_bundle.py
    # runs outside the steering tables (e.g. the alpha ablation), selected by glob
    python scripts/pack_judge_bundle.py --run_glob "Ministral-3-14B-Instruct-2512-BF16/steering_generation_*_alphaabl_*"

With --run_glob a run counts as complete once its generations file exists (07 writes
generations.scored.jsonl only after generation and re-scoring finish), whatever its row
count. Use --run_glob for every run outside the four-arm steering tables: the alpha
ablation (*_alphaabl_*, *_a010fp16_*), the 20-emotion experiment (*_spec_*) and its judge
ceiling (spec_goldstories_*).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shutil
import sys
import tarfile
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rejudge_steering import (generation_complete, read_jsonl, records_path, table_runs,  # noqa: E402
                              unique_records)
from src.steering_causal import _gen_key  # noqa: E402

BUNDLES = os.path.join(ROOT, "outputs", "_judge_bundles")
TEMPLATES = os.path.join(ROOT, "scripts", "judge_bundle")
MODELS = ["Qwen3-8B", "gemma-4-E4B-it", "Qwen2.5-7B-Instruct", "Ministral-3-14B-Instruct-2512-BF16"]
CALIB_MODELS = ["Ministral-3-14B-Instruct-2512-BF16", "Qwen3-8B", "gemma-4-E4B-it"]
FIELDS = ("target", "source", "prompt_idx", "emotion", "condition", "alpha", "dir_idx", "text")


def run_id(d):
    return f"{os.path.basename(os.path.dirname(d))}__{os.path.basename(d)}"


def needs_judge(d):
    """(some generation lacks a verdict, n generations, n generations with a verdict).
    A judged row whose verdict failed (j_emotion null) does not count as judged."""
    jp = os.path.join(d, "judged.jsonl")
    gens = {_gen_key(r) for r in unique_records(d)}
    ok = ({_gen_key(r) for r in read_jsonl(jp) if r.get("j_emotion") is not None}
          if os.path.exists(jp) else set())
    n_j = len(gens & ok)
    return n_j < len(gens), len(gens), n_j


def extract_prompt_module():
    """The judge prompt and parser, verbatim from src/steering_causal.py."""
    path = os.path.join(ROOT, "src", "steering_causal.py")
    src = open(path, encoding="utf-8").read()
    want = {"_LANG_NAME", "_judge_messages", "_judge_json_object", "_judge_bool", "_parse_judge"}
    parts = []
    for node in ast.parse(src).body:
        name = getattr(node, "name", None) or (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in want:
            parts.append(ast.get_source_segment(src, node))
            want.discard(name)
    assert not want, f"not found in steering_causal.py: {want}"
    head = ('"""Judge prompt and parser, copied verbatim from the project\'s src/steering_causal.py\n'
            f'by scripts/pack_judge_bundle.py on {datetime.now():%F}. Do not edit: the verdicts must\n'
            'be comparable with the ones the original pipeline collected through NVIDIA NIM."""\n'
            "import json\nimport re\nfrom typing import List, Optional\n\n\n")
    return head + "\n\n\n".join(parts) + "\n"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def calibration_sample(n_per_lang, seed):
    """NIM-judged rows from complete runs, stratified by target language, every arm/model."""
    rng = random.Random(seed)
    by_lang = defaultdict(list)
    for d in table_runs(CALIB_MODELS):
        # "complete" here is the row-count rule the paper's calibration set was drawn with
        # (a judged row per generation, failed verdicts included); those rows are skipped below
        jp = os.path.join(d, "judged.jsonl")
        if (d.endswith("_en2en") or not os.path.exists(jp)
                or len(read_jsonl(jp)) < len(unique_records(d))):
            continue
        texts = {_gen_key(r): r for r in unique_records(d)}
        for j in read_jsonl(os.path.join(d, "judged.jsonl")):
            g = texts.get(_gen_key(j))
            if g is None or j.get("j_emotion") is None:
                continue
            row = {k: g.get(k) for k in FIELDS}
            row.update(ref_emotion=j["j_emotion"], ref_language_ok=j["j_language_ok"],
                       ref_fluency=j["j_fluency"])
            by_lang[g["target"]].append((run_id(d), row))
    out = defaultdict(list)
    for lang, rows in sorted(by_lang.items()):
        rng.shuffle(rows)
        for rid, row in rows[:n_per_lang]:
            out[rid].append(row)
    return out


README = """# gpt-oss-120b steering judge, bundle {n}

Packed {date} by `scripts/pack_judge_bundle.py` (emotion-langcal).

## What this is

Generations of LLM steering runs that need a verdict from **openai/gpt-oss-120b**: the
dominant emotion of each text, whether it is written in the requested language, and a
fluency rating from 1 to 5. The paper's verdicts came from gpt-oss-120b hosted on NVIDIA
NIM; the model left NIM on 2026-09-03, so the same open weights are served here with vLLM.
Runs that are already fully judged are not included. For the new verdicts to be comparable
with the old ones, **the request must be exactly the original one**; `judge_gptoss.py`
fixes it, do not change it.

- Runs to judge: **{n_runs}, {n_rows} rows** (details in `manifest.json`)
{calib_line}
- Estimate: one H100 at `--concurrency 64`, about 300-600 output tokens per row, about {eta}.

## What must not change (it would make the results incomparable)

- Model: the original `openai/gpt-oss-120b` weights (MXFP4); no other quantization, not 20b.
- Request: `temperature=0.0, top_p=1.0, max_tokens=4096`, no `reasoning_effort` (server
  default), one system and one user message (`judge_prompt.py`, extracted verbatim).
- Do not edit the requests in `judge_prompt.py` or `judge_gptoss.py`.

## Steps

### 1. Environment (Python >= 3.10, an H100 with CUDA)

```bash
python -m venv vllm-env && source vllm-env/bin/activate    # or conda
pip install -U vllm requests          # vLLM >= 0.10.2 supports gpt-oss; the latest is fine
```

### 2. Weights (about 65 GB)

```bash
pip install -U huggingface_hub
hf download openai/gpt-oss-120b --exclude "original/*" --exclude "metal/*" \\
    --local-dir ./gpt-oss-120b
```

If this machine cannot reach Hugging Face, download the same folder elsewhere and copy it over.

### 3. Start the vLLM server

```bash
vllm serve ./gpt-oss-120b --served-model-name openai/gpt-oss-120b \\
    --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 128 --port 8000
```

- With several H100s, start one server per card (`CUDA_VISIBLE_DEVICES=i`, ports 8000,
  8001, ...) and pass all URLs, comma-separated, to `--base_url`; this gives more
  throughput than tensor parallelism.
- Wait for `Application startup complete` in the log before going on.

### 4. Smoke test (the answer must be in `content`)

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{{
  "model": "openai/gpt-oss-120b", "temperature": 0, "top_p": 1, "max_tokens": 512,
  "messages": [{{"role": "user", "content": "Reply with the JSON {{\\"ok\\": true}} only."}}]}}' \\
  | python -c "import sys,json; m=json.load(sys.stdin)['choices'][0]['message']; print(repr(m.get('content')))"
```

This should print a string containing `{{"ok": true}}`. If `content` is empty and the JSON
is in `reasoning` / `reasoning_content`, `judge_gptoss.py` falls back to it and you can go
on. If raw harmony markup (`<|channel|>` and the like) appears in `content`, vLLM is too
old; upgrade it.

### 5. Calibration (required; continue to step 6 only if it passes){calib_step}

### 6. Judge

```bash
python judge_gptoss.py --inputs inputs --out results --concurrency 64 \\
    --base_url http://localhost:8000/v1        # several servers: comma-separated
```

- Resumable: rerunning the same command skips finished rows and retries failed ones.
- At the end it prints `ALL DONE: ... unparsed (x%)`; `results/SUMMARY.json` has per-run
  counts. Unparsed should normally be below 1%. If a run is higher, run the same command
  again (failed rows are retried).
- Throughput: `--concurrency` can go to 128-256 (raise the server's `--max-num-seqs` too).

### 7. What to send back

```bash
tar czf judge_results_bundle{n}.tar.gz results/ results_calibration/ manifest.json
```

Also report the full output of `calib_check.py` (step 5), the final `ALL DONE` line of
step 6, the vLLM version (`python -c "import vllm; print(vllm.__version__)"`) and the
number of GPUs. Import the results with `scripts/import_judge_bundle.py`.

## File formats

- `inputs/<run_id>.jsonl`: one generation per line, fields `target, source, prompt_idx,
  emotion, condition, alpha, dir_idx, text`. `run_id` = `<reader model>__<run directory>`.
  Rows of some runs carry `judge_options` (the emotion labels offered, for example 20
  emotions); `judge_gptoss.py` uses it in place of the default four emotions.
- `results/<run_id>.judged.jsonl`: the first 7 fields unchanged plus `j_emotion,
  j_language_ok, j_fluency` (null on failure, with `_error`). Same format as the
  pipeline's `judged.jsonl`.
- `calibration/<run_id>.jsonl`: additionally `ref_emotion, ref_language_ok, ref_fluency`,
  the verdicts the NIM-hosted gpt-oss-120b gave.
"""

CALIB_STEP = """

```bash
python judge_gptoss.py --inputs calibration --out results_calibration --concurrency 64
python calib_check.py --calib calibration --results results_calibration
```

These {n} rows were already judged by the NIM-hosted gpt-oss-120b (13 languages, all
conditions). Continue only if `calib_check.py` prints `PASS`. On `FAIL` (hit agreement
< 0.92 or parse rate < 97%) **stop** and report the full output; do not tune parameters
to force it through."""

NO_CALIB_STEP = """

This bundle has no calibration set (the first bundle had one). If the machine, the vLLM
version or the weights changed, rerun the calibration of the first bundle before judging."""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--calibration", choices=["auto", "yes", "no"], default="auto",
                    help="include the agreement set (auto: only in the first bundle)")
    ap.add_argument("--n_calib_per_lang", type=int, default=24)
    ap.add_argument("--resend", action="store_true", help="include runs already packed before")
    ap.add_argument("--run_glob", action="append", default=[],
                    help="pack run directories matching this glob under analysis/ instead of the table runs "
                         "(repeatable)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    os.makedirs(BUNDLES, exist_ok=True)
    sent_path = os.path.join(BUNDLES, "sent.json")
    sent = json.load(open(sent_path)) if os.path.exists(sent_path) else {}
    runs, skipped = [], []
    if args.run_glob:
        import glob
        cand = sorted({d for g in args.run_glob for d in glob.glob(os.path.join(ROOT, "analysis", g)) if os.path.isdir(d)})
    else:
        cand = table_runs([m for m in args.models.split(",") if m])
    for d in cand:
        rid = run_id(d)
        need, n_gen, n_j = needs_judge(d)
        if not need:
            continue
        ok = (records_path(d) is not None if args.run_glob else generation_complete(d)[0])
        if not ok:
            skipped.append(f"{rid} (still generating: {n_gen} rows)")
        elif rid in sent and not args.resend:
            skipped.append(f"{rid} (already in bundle {sent[rid]})")
        else:
            runs.append((d, rid, n_gen, n_j))
    for d, rid, n_gen, n_j in runs:
        print(f"  pack {rid}: {n_gen} rows (judged so far: {n_j})")
    for s in skipped:
        print(f"  skip {s}")
    n_rows = sum(r[2] for r in runs)
    print(f"{len(runs)} runs, {n_rows} rows to judge")
    if args.dry_run or not runs:
        return

    n = 1 + max([int(v) for v in sent.values()] or [0])
    with_calib = args.calibration == "yes" or (args.calibration == "auto" and n == 1)
    bdir = os.path.join(BUNDLES, f"judge_bundle_{n}")
    os.makedirs(os.path.join(bdir, "inputs"))
    manifest = {"bundle": n, "created": datetime.now().isoformat(timespec="seconds"),
                "judge": "openai/gpt-oss-120b", "runs": []}
    for d, rid, n_gen, n_j in runs:
        rows = [{k: r.get(k) for k in FIELDS} for r in unique_records(d)]
        # 07 --judge_emotions: the run is judged against its own label set
        jo = os.path.join(d, "judge_emotions.json")
        if os.path.exists(jo):
            with open(jo) as f:
                options = json.load(f)
            for r in rows:
                r["judge_options"] = options
        write_jsonl(os.path.join(bdir, "inputs", rid + ".jsonl"), rows)
        manifest["runs"].append({"run_id": rid, "run_dir": os.path.relpath(d, ROOT), "rows": len(rows),
                                 "previously_judged_rows": n_j})
    n_calib = 0
    if with_calib:
        os.makedirs(os.path.join(bdir, "calibration"))
        for rid, rows in calibration_sample(args.n_calib_per_lang, seed=20261004).items():
            write_jsonl(os.path.join(bdir, "calibration", rid + ".jsonl"), rows)
            n_calib += len(rows)
        manifest["calibration_rows"] = n_calib
    with open(os.path.join(bdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    with open(os.path.join(bdir, "judge_prompt.py"), "w", encoding="utf-8") as f:
        f.write(extract_prompt_module())
    for name in ("judge_gptoss.py", "calib_check.py"):
        shutil.copy2(os.path.join(TEMPLATES, name), os.path.join(bdir, name))
    hours = n_rows / (3 * 3600)        # ~3 rows/s on one H100 at concurrency 64 (conservative)
    with open(os.path.join(bdir, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(
            n=n, date=f"{datetime.now():%F %H:%M}", n_runs=len(runs), n_rows=n_rows,
            calib_line=(f"- Calibration set: {n_calib} rows already judged by the NIM-hosted "
                        "gpt-oss-120b, to confirm the self-hosted model agrees"
                        if with_calib else "- Calibration set: none (see step 5)"),
            eta=f"{max(hours, 0.5):.1f} hours (conservative; scales down linearly with more H100s)",
            calib_step=CALIB_STEP.format(n=n_calib) if with_calib else NO_CALIB_STEP))
    tar_path = os.path.join(BUNDLES, f"judge_bundle_{n}.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(bdir, arcname=f"judge_bundle_{n}")
    for _, rid, _, _ in runs:
        sent[rid] = n
    with open(sent_path, "w") as f:
        json.dump(sent, f, indent=1, sort_keys=True)
    print(f"-> {os.path.relpath(tar_path, ROOT)} ({os.path.getsize(tar_path) / 1e6:.1f} MB), "
          f"{len(runs)} runs, {n_rows} rows, calibration {n_calib}")


if __name__ == "__main__":
    main()
