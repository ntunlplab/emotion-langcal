#!/usr/bin/env python3
"""Translate sentence units to English with NLLB-200 (runs on the GPU node).

    python nllb_translate.py --model <dir> --units units.jsonl --out translations.jsonl

units.jsonl rows: {"id", "src" (NLLB code, e.g. yor_Latn), "text"}. Output rows {"id", "en"}.
Resumable: ids already in --out are skipped. Units are grouped by source language and
sorted by length so each batch pads little.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--beams", type=int, default=4)
    a = ap.parse_args()
    units = [json.loads(x) for x in open(a.units, encoding="utf-8") if x.strip()]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["id"] for x in open(a.out, encoding="utf-8") if x.strip()}
    todo = defaultdict(list)
    for u in units:
        if u["id"] not in done:
            todo[u["src"]].append(u)
    print(f"{len(units)} units, {len(done)} done, {sum(map(len, todo.values()))} to run", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    t0, n = time.time(), 0
    with open(a.out, "a", encoding="utf-8") as f:
        for src, us in sorted(todo.items()):
            tok.src_lang = src
            us.sort(key=lambda u: len(u["text"]))
            for i in range(0, len(us), a.batch):
                b = us[i:i + a.batch]
                enc = tok([u["text"] for u in b], return_tensors="pt", padding=True,
                          truncation=True, max_length=400).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=a.beams,
                                         max_new_tokens=min(400, int(enc["input_ids"].shape[1] * 2) + 16))
                for u, t in zip(b, tok.batch_decode(gen, skip_special_tokens=True)):
                    f.write(json.dumps({"id": u["id"], "en": t}, ensure_ascii=False) + "\n")
                f.flush()
                n += len(b)
                if (i // a.batch) % 20 == 0:
                    print(f"  {src} {i + len(b)}/{len(us)}  {n / (time.time() - t0):.1f} units/s", flush=True)
    print("JOB_DONE", flush=True)


if __name__ == "__main__":
    main()
