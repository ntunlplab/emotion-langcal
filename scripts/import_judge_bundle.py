#!/usr/bin/env python3
"""Bring self-hosted gpt-oss-120b verdicts from a judge bundle back into the run dirs.

Counterpart of scripts/pack_judge_bundle.py. Point it at the unpacked results that
came back from the H100 machine (a directory holding results/ and manifest.json).
For every run in the manifest it checks that each generation has exactly one verdict
(rows still without one stay null and are retried by the next bundle), then writes judged.jsonl in the run directory -- the file 07_steering_causal.py and
scripts/steering_tables.py read -- after moving any partial NIM-era judged.jsonl to
judged.jsonl.nim_partial.bak. A judge_provenance.json records where the verdicts came
from, so these runs stay distinguishable from the NIM-judged ones.

    python scripts/import_judge_bundle.py --results ~/judge_results_bundle1 --dry_run
    python scripts/import_judge_bundle.py --results ~/judge_results_bundle1 --calib_report calib.txt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rejudge_steering import read_jsonl, unique_records  # noqa: E402
from src.steering_causal import _gen_key  # noqa: E402

JUDGED_FIELDS = ("target", "source", "prompt_idx", "emotion", "condition", "alpha", "dir_idx",
                 "j_emotion", "j_language_ok", "j_fluency")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="directory with results/ and manifest.json")
    ap.add_argument("--calib_report", default=None,
                    help="optional text file with the calib_check.py output, stored in provenance")
    ap.add_argument("--note", default="", help="free text for provenance (vLLM version, GPUs)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.results, "manifest.json")))
    calib = open(args.calib_report).read() if args.calib_report else None
    ok_n, problems = 0, []
    for run in manifest["runs"]:
        rid, rdir = run["run_id"], os.path.join(ROOT, run["run_dir"])
        rp = os.path.join(args.results, "results", rid + ".judged.jsonl")
        if not os.path.exists(rp):
            problems.append(f"{rid}: no results file")
            continue
        # generations.scored.jsonl, or generations.jsonl when only that exists (released dataset)
        gens = {_gen_key(r) for r in unique_records(rdir)}
        rows, seen = [], set()
        for r in read_jsonl(rp):
            k = _gen_key(r)
            if k in seen:
                continue                       # keep the first verdict for a key
            seen.add(k)
            rows.append({f: r.get(f) for f in JUDGED_FIELDS})
        missing, extra = gens - seen, seen - gens
        unparsed = sum(r["j_emotion"] is None for r in rows)
        if missing or extra:
            problems.append(f"{rid}: {len(missing)} generations without a verdict, {len(extra)} unknown keys")
            continue
        print(f"  {rid}: {len(rows)} verdicts, {unparsed} unparsed ({100 * unparsed / len(rows):.2f}%)")
        if args.dry_run:
            ok_n += 1
            continue
        jp = os.path.join(rdir, "judged.jsonl")
        if os.path.exists(jp):
            shutil.move(jp, jp + ".nim_partial.bak")
        with open(jp + ".tmp", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(jp + ".tmp", jp)
        with open(os.path.join(rdir, "judge_provenance.json"), "w") as f:
            json.dump({"judge": "openai/gpt-oss-120b", "host": "self-hosted vLLM (H100), not NIM",
                       "bundle": manifest["bundle"], "imported": datetime.now().isoformat(timespec="seconds"),
                       "rows": len(rows), "unparsed": unparsed, "note": args.note,
                       "calibration_report": calib}, f, indent=1)
        ok_n += 1
    print(f"{'would import' if args.dry_run else 'imported'} {ok_n}/{len(manifest['runs'])} runs")
    for p in problems:
        print("  !!", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
