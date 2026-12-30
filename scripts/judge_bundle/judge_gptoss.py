#!/usr/bin/env python3
"""Judge steering generations with gpt-oss-120b on an OpenAI-compatible endpoint.

Written for a self-hosted vLLM server; a hosted endpoint works too: pass its URL with
--base_url and put its key in the variable named by --api_key_env (default NVAPI_KEY;
without it the request carries "Bearer EMPTY", which a local vLLM server accepts).

Shipped inside a judge bundle (see README.md next to this file). Reproduces the
request the original pipeline sent to NVIDIA NIM, field for field:
    model=openai/gpt-oss-120b, temperature=0.0, top_p=1.0, max_tokens=4096,
    stream=False, messages=judge_prompt._judge_messages(text, target, EMOTIONS)
A row may carry its own label set in `judge_options` (runs that steer more than the
four default emotions); it replaces EMOTIONS for that row.
and parses the reply with judge_prompt._parse_judge (both copied verbatim from the
project's src/steering_causal.py when the bundle was packed). No reasoning_effort is
sent -- the original requests did not send one either.

    python judge_gptoss.py --inputs inputs --out results
    python judge_gptoss.py --inputs calibration --out results_calibration
    python judge_gptoss.py --inputs inputs --out results \
        --base_url http://localhost:8000/v1,http://localhost:8001/v1   # one server per GPU
    NVAPI_KEY=... python judge_gptoss.py --inputs inputs --out results --base_url https://<host>/v1

Resumable: rows already in results/<run_id>.judged.jsonl with a verdict are skipped.
Rows whose verdict failed (HTTP error or unparseable reply) are retried in up to
--repair_passes extra passes, then kept with null fields (the pipeline drops those).
Needs only the standard library plus `requests`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_prompt import _judge_messages, _parse_judge  # noqa: E402

# Order matters: it is the order the options are listed in the prompt.
EMOTIONS = ["happy", "loving", "sad", "angry"]
KEY_FIELDS = ("target", "prompt_idx", "emotion", "condition", "alpha", "dir_idx")
OUT_FIELDS = ("target", "source", "prompt_idx", "emotion", "condition", "alpha", "dir_idx")


def gen_key(r):
    # identical to src.steering_causal._gen_key
    return (r["target"], int(r["prompt_idx"]), r.get("emotion") or "_",
            r["condition"], float(r["alpha"]), int(r.get("dir_idx", 0)))


def read_jsonl(path):
    # split("\n"), not splitlines(): generations can contain U+2028/U+2029/U+0085.
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f.read().split("\n") if l.strip()]


class Judge:
    def __init__(self, base_urls, model, max_tokens, timeout, max_retries, api_key="EMPTY"):
        self.api_key = api_key
        self.urls = itertools.cycle([u.rstrip("/") + "/chat/completions" for u in base_urls])
        self.lock = threading.Lock()
        self.model, self.max_tokens = model, max_tokens
        self.timeout, self.max_retries = timeout, max_retries
        self.local = threading.local()

    def _session(self):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers.update({"Content-Type": "application/json",
                                         "Authorization": f"Bearer {self.api_key}"})
        return self.local.s

    def __call__(self, rec):
        payload = {"model": self.model, "temperature": 0.0, "top_p": 1.0,
                   "max_tokens": self.max_tokens, "stream": False,
                   "messages": _judge_messages(rec["text"], rec["target"],
                                               rec.get("judge_options") or EMOTIONS)}
        parsed, err = None, None
        for attempt in range(self.max_retries):
            with self.lock:
                url = next(self.urls)
            try:
                r = self._session().post(url, json=payload, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    err = f"HTTP {r.status_code}"
                    time.sleep(min(30.0, 2.0 ** attempt) + random.random())
                    continue
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                # vLLM puts the answer in `content` and the chain of thought in
                # `reasoning_content` (older) or `reasoning` (newer); NIM behaved the
                # same way. Fall back to the reasoning text only if content is empty,
                # exactly as the original pipeline did.
                text = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning")
                parsed = _parse_judge(text)
                err = None if parsed else "unparseable"
                break
            except Exception as exc:  # noqa: BLE001 -- one bad call must not abort the run
                err = f"{type(exc).__name__}: {str(exc)[:120]}"
                time.sleep(min(30.0, 2.0 ** attempt) + random.random())
        out = {k: rec.get(k) for k in OUT_FIELDS}
        out["dir_idx"] = rec.get("dir_idx", 0)
        out.update(parsed or {"j_emotion": None, "j_language_ok": None, "j_fluency": None})
        if err:
            out["_error"] = err
        return out


def judge_file(judge, in_path, out_path, concurrency, repair_passes):
    records = read_jsonl(in_path)
    for p in range(1 + repair_passes):
        done = {}
        if os.path.exists(out_path):
            for r in read_jsonl(out_path):
                if r.get("j_emotion") is not None:
                    done[gen_key(r)] = r
        # rewrite without failed rows so the file never holds a key twice
        with open(out_path + ".tmp", "w", encoding="utf-8") as f:
            for r in done.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(out_path + ".tmp", out_path)
        todo = [r for r in records if gen_key(r) not in done]
        if not todo:
            break
        if p:
            print(f"    repair pass {p}: {len(todo)} rows", flush=True)
        failed = 0
        with open(out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(concurrency) as pool:
            futs = [pool.submit(judge, r) for r in todo]
            for fut in as_completed(futs):
                jr = fut.result()
                failed += jr["j_emotion"] is None
                fout.write(json.dumps(jr, ensure_ascii=False) + "\n")
                fout.flush()
        if not failed:
            break
    rows = read_jsonl(out_path)
    return len(records), len({gen_key(r) for r in rows}), sum(r["j_emotion"] is None for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", required=True, help="directory of <run_id>.jsonl files")
    ap.add_argument("--out", required=True, help="directory for <run_id>.judged.jsonl")
    ap.add_argument("--base_url", default="http://localhost:8000/v1",
                    help="comma-separated OpenAI-compatible endpoints, requests round-robin")
    ap.add_argument("--api_key_env", default="NVAPI_KEY",
                    help="environment variable holding the endpoint's API key (unset: 'EMPTY', for vLLM)")
    ap.add_argument("--model", default="openai/gpt-oss-120b",
                    help="served model name (must be the model the server was started with)")
    ap.add_argument("--concurrency", type=int, default=64, help="in-flight requests in total")
    ap.add_argument("--max_tokens", type=int, default=4096, help="keep 4096: the original judge_max_tokens")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max_retries", type=int, default=12)
    ap.add_argument("--repair_passes", type=int, default=2)
    ap.add_argument("--only", default=None, help="comma-separated run_ids (default: all)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    judge = Judge(args.base_url.split(","), args.model, args.max_tokens, args.timeout, args.max_retries,
                  api_key=os.environ.get(args.api_key_env) or "EMPTY")
    files = sorted(f for f in os.listdir(args.inputs) if f.endswith(".jsonl"))
    if args.only:
        keep = set(args.only.split(","))
        files = [f for f in files if f[:-len(".jsonl")] in keep]
    summary_path = os.path.join(args.out, "SUMMARY.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    t_all = time.time()
    for i, f in enumerate(files, 1):
        run_id = f[:-len(".jsonl")]
        out_path = os.path.join(args.out, run_id + ".judged.jsonl")
        t = time.time()
        print(f"[{time.strftime('%F %T')}] ({i}/{len(files)}) {run_id}", flush=True)
        want, got, bad = judge_file(judge, os.path.join(args.inputs, f), out_path,
                                    args.concurrency, args.repair_passes)
        summary[run_id] = {"rows": want, "judged": got, "unparsed": bad,
                           "minutes": round((time.time() - t) / 60, 1)}
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=1, sort_keys=True)
        print(f"    {got}/{want} judged, {bad} unparsed, {(time.time() - t) / 60:.1f} min", flush=True)
    tot = sum(v["rows"] for v in summary.values())
    bad = sum(v["unparsed"] for v in summary.values())
    print(f"ALL DONE: {len(summary)} runs, {tot} rows, {bad} unparsed "
          f"({100 * bad / max(tot, 1):.2f}%), {(time.time() - t_all) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
