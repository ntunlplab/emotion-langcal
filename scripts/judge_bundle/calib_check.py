#!/usr/bin/env python3
"""Gate: does the self-hosted gpt-oss-120b agree with the NIM-hosted one?

calibration/<run_id>.jsonl rows carry the verdict the NIM-hosted gpt-oss-120b gave
(ref_emotion / ref_language_ok / ref_fluency). After
    python judge_gptoss.py --inputs calibration --out results_calibration
this compares the new verdicts against them and prints PASS / FAIL.

The number that matters is `hit agreement`: on steered rows, do both judges agree on
whether the injected emotion was hit? That is exactly what the steering tables count.

    python calib_check.py --calib calibration --results results_calibration
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_gptoss import gen_key, read_jsonl  # noqa: E402

PASS_HIT, PASS_PARSED = 0.92, 0.97


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calibration")
    ap.add_argument("--results", default="results_calibration")
    args = ap.parse_args()
    pairs = []
    for f in sorted(os.listdir(args.calib)):
        if not f.endswith(".jsonl"):
            continue
        ref = {gen_key(r): r for r in read_jsonl(os.path.join(args.calib, f))}
        rp = os.path.join(args.results, f[:-len(".jsonl")] + ".judged.jsonl")
        new = {gen_key(r): r for r in read_jsonl(rp)} if os.path.exists(rp) else {}
        pairs += [(ref[k], new.get(k)) for k in ref]
    n = len(pairs)
    parsed = [(a, b) for a, b in pairs if b and b.get("j_emotion") is not None]
    emo = sum(a["ref_emotion"] == b["j_emotion"] for a, b in parsed) / max(len(parsed), 1)
    st = [(a, b) for a, b in parsed if a["condition"] != "baseline"]
    hit = sum((a["ref_emotion"] == a["emotion"]) == (b["j_emotion"] == a["emotion"]) for a, b in st) / max(len(st), 1)
    lo = [(a, b) for a, b in parsed if a["ref_language_ok"] is not None and b["j_language_ok"] is not None]
    lang = sum(a["ref_language_ok"] == b["j_language_ok"] for a, b in lo) / max(len(lo), 1)
    fl = [(a, b) for a, b in parsed if a["ref_fluency"] is not None and b["j_fluency"] is not None]
    mae = sum(abs(a["ref_fluency"] - b["j_fluency"]) for a, b in fl) / max(len(fl), 1)
    per = defaultdict(list)
    for a, b in st:
        per[a["target"]].append((a["ref_emotion"] == a["emotion"]) == (b["j_emotion"] == a["emotion"]))
    print(f"rows {n} | parsed {len(parsed) / max(n, 1):.3f} | emotion agreement {emo:.3f} | "
          f"hit agreement {hit:.3f} | language_ok agreement {lang:.3f} | fluency MAE {mae:.2f}")
    print("hit agreement by language: " + ", ".join(f"{l} {sum(v) / len(v):.2f}" for l, v in sorted(per.items())))
    ok = hit >= PASS_HIT and len(parsed) / max(n, 1) >= PASS_PARSED
    print(f"{'PASS' if ok else 'FAIL'} (needs hit agreement >= {PASS_HIT} and parsed >= {PASS_PARSED})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
