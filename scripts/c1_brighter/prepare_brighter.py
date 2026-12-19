#!/usr/bin/env python3
"""C1 step 0: BRIGHTER test split -> an isolated story tree for activation extraction.

BRIGHTER (brighter-dataset/BRIGHTER-emotion-categories) is human-written, multi-label
emotion data. Seven of its languages overlap ours. Four of its six categories map onto
our core-20 labels (as in src/brighter.py): anger->angry, fear->afraid, joy->happy,
sadness->sad; disgust and surprise have no counterpart and are only kept in the labels.

Writes, per language, under outputs_brighter/<lang>/stories/:
  brighter_test.jsonl     {id, emotion, topic, text} for scripts/02_extract_activations.py.
                          `emotion` is the mapped label when exactly one of the four is
                          set, else "other" (multi-label or none of the four); 02 only
                          needs a string here.
  brighter_labels.json    id -> {anger, disgust, fear, joy, sadness, surprise} (0/1)
Nothing under outputs/ is touched. Needs the `datasets` package (gemma12b env).

    python scripts/c1_brighter/prepare_brighter.py
"""
from __future__ import annotations

import json
import os
from collections import Counter

from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HF = "brighter-dataset/BRIGHTER-emotion-categories"
LANG_MAP = {"en": "eng", "zh": "chn", "de": "deu", "es": "esp", "pt": "ptbr", "sw": "swa", "yo": "yor"}
CATS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
MAP4 = {"anger": "angry", "fear": "afraid", "joy": "happy", "sadness": "sad"}
OUT = os.path.join(ROOT, "outputs_brighter")


def main():
    summary = {}
    for lang, cfg in LANG_MAP.items():
        ds = load_dataset(HF, cfg, split="test")
        stories, labels, seen = [], {}, set()
        for i, ex in enumerate(ds):
            text = (ex.get("text") or "").strip()
            if not text:
                continue
            sid = f"brighter_{cfg}_test_{ex.get('id') or i}"
            if sid in seen:
                sid = f"{sid}_{i}"
            seen.add(sid)
            lab = {c: int(ex[c] or 0) if c in ds.column_names else 0 for c in CATS}
            on4 = [c for c in MAP4 if lab[c]]
            emotion = MAP4[on4[0]] if len(on4) == 1 else "other"
            stories.append({"id": sid, "emotion": emotion, "topic": "brighter", "text": text})
            labels[sid] = lab
        d = os.path.join(OUT, lang, "stories")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "brighter_test.jsonl"), "w", encoding="utf-8") as f:
            for r in stories:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(labels, open(os.path.join(d, "brighter_labels.json"), "w"), ensure_ascii=False)
        c = Counter(r["emotion"] for r in stories)
        summary[lang] = {"config": cfg, "rows": len(stories), **dict(sorted(c.items()))}
        print(lang, summary[lang], flush=True)
    json.dump(summary, open(os.path.join(OUT, "brighter_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
