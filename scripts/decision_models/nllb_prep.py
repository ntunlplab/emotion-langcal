#!/usr/bin/env python3
"""Translate low-resource stimuli to English with NLLB-200, then re-annotate.

Two questions:
  stories  Is Yoruba's low annotator AUROC a property of the stories or of the annotators'
           Yoruba? The sampled stories of sw, ps, yo (and zh as a high-resource control) are
           translated to English and re-labelled by the same four decision models. If the
           English version scores clearly higher, the annotators' reading of the language was
           the bottleneck; if not, the stories themselves carry less recoverable emotion.
  prompts  The translated prompt material had no native-speaker review. Topics, story
           openings, instructions and emotion words of all 13 non-English languages are
           back-translated to English and compared with the English source (chrF).

    prepare   (here)   -> glide_runs/nllb/units.jsonl, one sentence per row
    [GPU]     nllb_translate.py units.jsonl -> translations.jsonl
    assemble  (here)   -> glide_runs/stories_nllb/requests.jsonl (annotator input)
                          analysis/robustness/nllb_backtranslation.md (prompt chrF)

    python scripts/decision_models/nllb_prep.py prepare
    python scripts/decision_models/nllb_prep.py assemble
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "glide_runs/nllb"
NLLB = {"en": "eng_Latn", "zh": "zho_Hant", "ko": "kor_Hang", "ja": "jpn_Jpan", "fr": "fra_Latn",
        "de": "deu_Latn", "pt": "por_Latn", "es": "spa_Latn", "ar": "arb_Arab", "it": "ita_Latn",
        "nl": "nld_Latn", "sw": "swh_Latn", "yo": "yor_Latn", "ps": "pbt_Arab"}
STORY_LANGS = ["sw", "ps", "yo", "zh"]
PROMPT_LANGS = [l for l in NLLB if l != "en"]
STORY_RUNS = {"stories_full": "gemma", "stories_gpt": "gptoss"}

_SPLIT = re.compile(r"(?<=[.!?;؟۔])\s+|(?<=[。！？；])")


def sentences(text):
    out = [s.strip() for s in _SPLIT.split(text.strip()) if s and s.strip()]
    return out or [text.strip()]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def prompt_material():
    """(kind, key, lang, text, english reference) for every non-English language."""
    cfg = yaml.safe_load(open(ROOT / "config/languages.yaml", encoding="utf-8"))
    cfg = cfg.get("languages", cfg)
    en = cfg["en"]
    en_topics = [x.strip() for x in open(ROOT / en["topics_file"], encoding="utf-8") if x.strip()]
    seeds = lambda l: read_jsonl(ROOT / f"data/steering_seeds_semantic200/neutral_continuation_seeds_{l}.jsonl")
    en_open = {r["id"].rsplit("_", 1)[1]: r["text"] for r in seeds("en")}
    rows = []
    for l in PROMPT_LANGS:
        c = cfg[l]
        topics = [x.strip() for x in open(ROOT / c["topics_file"], encoding="utf-8") if x.strip()]
        assert len(topics) == len(en_topics), (l, len(topics))
        rows += [("topic", f"{i:03d}", l, t, en_topics[i]) for i, t in enumerate(topics)]
        for r in seeds(l):
            k = r["id"].rsplit("_", 1)[1]
            if k in en_open:
                rows.append(("opening", k, l, r["text"], en_open[k]))
        for key in ("story_instruction", "continuation_instruction"):
            rows.append(("instruction", key, l, c[key].split("{")[0].strip(), en[key].split("{")[0].strip()))
        for e, w in c["emotion_words"].items():
            rows.append(("emotion_word", e, l, w, en["emotion_words"][e]))
    return rows


def prepare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    units, n_story = [], 0
    for run, gen in STORY_RUNS.items():
        for r in read_jsonl(ROOT / f"glide_runs/{run}/requests.jsonl"):
            if r["lang"] not in STORY_LANGS:
                continue
            n_story += 1
            for k, s in enumerate(sentences(r["state"]["story"])):
                units.append({"id": f"S|{r['id']}|{k:02d}", "src": NLLB[r["lang"]], "text": s})
    rows = prompt_material()
    for kind, key, l, text, _ in rows:
        parts = sentences(text) if kind == "opening" else [text]
        for k, s in enumerate(parts):
            units.append({"id": f"P|{kind}|{l}|{key}|{k:02d}", "src": NLLB[l], "text": s})
    with open(OUT / "units.jsonl", "w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"{n_story} stories, {len(rows)} prompt items, {len(units)} sentence units -> {OUT / 'units.jsonl'}")


def chrf(hyp, ref):
    import sacrebleu
    return sacrebleu.sentence_chrf(hyp, [ref]).score


def assemble(a):
    tr = {r["id"]: r["en"] for r in read_jsonl(OUT / "translations.jsonl")}
    # ---- stories -> annotator requests
    parts = defaultdict(dict)
    for k, v in tr.items():
        if k.startswith("S|"):
            _, sid, n = k.split("|")
            parts[sid][int(n)] = v
    out_dir = ROOT / "glide_runs/stories_nllb"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_dir / "requests.jsonl", "w", encoding="utf-8") as f:
        for run in STORY_RUNS:
            for r in read_jsonl(ROOT / f"glide_runs/{run}/requests.jsonl"):
                if r["lang"] not in STORY_LANGS:
                    continue
                p = parts.get(r["id"])
                if not p or len(p) != len(sentences(r["state"]["story"])):
                    continue
                r = dict(r, id="nllb::" + r["id"], translated_from=r["lang"],
                         state={"story": " ".join(p[i] for i in sorted(p))})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} translated story requests -> {out_dir / 'requests.jsonl'}")
    # ---- prompt material -> chrF against the English source
    md = ["# Back-translation of the prompt material (NLLB-200 3.3B to English)", "",
          "chrF of the back-translation against the English source, median per language. "
          "Emotion words: share whose back-translation contains the English word.", "",
          "| lang | topics | openings | instructions | emotion words |", "|---|---|---|---|---|"]
    import statistics as st
    res = {}
    for kind, key, l, text, ref in prompt_material():
        segs = sorted((k for k in tr if k.startswith(f"P|{kind}|{l}|{key}|")))
        if not segs:
            continue
        hyp = " ".join(tr[k] for k in segs)
        if kind == "emotion_word":
            res.setdefault((l, kind), []).append(float(ref.lower() in hyp.lower()))
        else:
            res.setdefault((l, kind), []).append(chrf(hyp, ref))
    for l in PROMPT_LANGS:
        g = lambda k, f=st.median: f(res[(l, k)]) if res.get((l, k)) else float("nan")
        md.append(f"| {l} | {g('topic'):.1f} | {g('opening'):.1f} | {g('instruction'):.1f} | "
                  f"{g('emotion_word', st.mean):.0%} |")
    rep = ROOT / "analysis/robustness/nllb_backtranslation.md"
    rep.write_text("\n".join(md) + "\n")
    print("\n".join(md)); print("->", rep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("assemble")
    a = ap.parse_args()
    {"prepare": prepare, "assemble": assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
