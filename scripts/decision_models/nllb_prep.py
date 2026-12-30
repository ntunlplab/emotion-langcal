#!/usr/bin/env python3
"""Translate low-resource stimuli to English with NLLB-200, then re-annotate.

Two questions:
  stories  Is Yoruba's low annotator AUROC a property of the stories or of the annotators'
           Yoruba? The sampled Gemma-4 stories of sw, ps, yo (and zh as a high-resource
           control), 1,050 per language, are translated to English and re-labelled by the
           same four decision models (--story_runs stories_full,stories_gpt adds the
           GPT-OSS sample). If the
           English version scores clearly higher, the annotators' reading of the language was
           the bottleneck; if not, the stories themselves carry less recoverable emotion.
  prompts  The translated prompt material had no native-speaker review. Topics, story
           openings, instructions and emotion words of all 13 non-English languages are
           back-translated to English and compared with the English source (chrF).

    prepare   (here)   -> glide_runs/nllb/units.jsonl, one sentence per row
    [GPU]     nllb_translate.py units.jsonl -> translations.jsonl
    assemble  (here)   -> glide_runs/stories_nllb/requests.jsonl (annotator input)
                          analysis/robustness/nllb_backtranslation.md (prompt chrF)
    [GPU]     glide_validate.py run on stories_nllb/requests.jsonl, one
              results_<annotator>.jsonl per decision model
    compare   (here)   -> analysis/robustness/nllb_stories.md: macro AUROC over the 20
                          emotions per annotator, original language -> English translation

    python scripts/decision_models/nllb_prep.py prepare
    python scripts/decision_models/nllb_prep.py assemble
    python scripts/decision_models/nllb_prep.py compare

prepare, assemble and compare must be given the same --story_runs.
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
NLLB = {"en": "eng_Latn", "zh": "zho_Hant", "ko": "kor_Hang", "ja": "jpn_Jpan", "fr": "fra_Latn",
        "de": "deu_Latn", "pt": "por_Latn", "es": "spa_Latn", "ar": "arb_Arab", "it": "ita_Latn",
        "nl": "nld_Latn", "sw": "swh_Latn", "yo": "yor_Latn", "ps": "pbt_Arab"}
STORY_LANGS = ["sw", "ps", "yo", "zh"]
PROMPT_LANGS = [l for l in NLLB if l != "en"]
# request folder (glide_validate.py prepare-stories output) -> generator label
STORY_RUNS = {"stories_full": "Gemma", "stories_gpt": "GPT-OSS"}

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


def story_runs(a):
    runs = [x for x in a.story_runs.split(",") if x]
    bad = [x for x in runs if x not in STORY_RUNS]
    if bad:
        sys.exit(f"!! unknown --story_runs {bad}; choose from {list(STORY_RUNS)}")
    return runs


def prepare(a):
    OUT = a.runs / "nllb"
    OUT.mkdir(parents=True, exist_ok=True)
    units, n_story = [], 0
    for run in story_runs(a):
        for r in read_jsonl(a.runs / run / "requests.jsonl"):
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
    tr = {r["id"]: r["en"] for r in read_jsonl(a.runs / "nllb" / "translations.jsonl")}
    # ---- stories -> annotator requests
    parts = defaultdict(dict)
    for k, v in tr.items():
        if k.startswith("S|"):
            _, sid, n = k.split("|")
            parts[sid][int(n)] = v
    out_dir = a.runs / "stories_nllb"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_dir / "requests.jsonl", "w", encoding="utf-8") as f:
        for run in story_runs(a):
            for r in read_jsonl(a.runs / run / "requests.jsonl"):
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
    rep = a.report_dir / "nllb_backtranslation.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print("->", rep)


def compare(a):
    """Macro AUROC before and after translation, per generator, language and annotator.
    Same metric as compare_annotators.py (emotional stories only, one-vs-rest on
    P(emotion)); "before" is the annotator's result on the same sampled stories."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compare_annotators as C
    after = C.collect(str(a.runs / "stories_nllb"))
    if not after:
        sys.exit(f"!! no results_<annotator>.jsonl in {a.runs / 'stories_nllb'}")
    annots = C.ordered(after)
    md = ["# Low-resource stories translated to English (NLLB-200 3.3B), re-labelled by the same annotators", "",
          "Macro AUROC over the 20 emotions, original language -> English translation. "
          "zh is the high-resource control for translation loss.", "",
          "| generator | lang | " + " | ".join(C.ANNOT_LABEL.get(x, x) for x in annots) + " |",
          "|---|---|" + "---|" * len(annots)]
    for run in story_runs(a):
        before = C.collect(str(a.runs / run))
        for l in STORY_LANGS:
            cells = []
            for x in annots:
                aft = [r for r in after[x] if r["id"].startswith("nllb::")
                       and r["id"][len("nllb::"):].split("::")[0] == ("story" if run == "stories_full" else "story-gptoss")
                       and r["lang"] == l]
                ids = {r["id"][len("nllb::"):] for r in aft}
                bef = [r for r in before.get(x, []) if r["id"] in ids]
                mb = C.story_metrics(bef).get(l, {}).get("auroc") if bef else None
                ma = C.story_metrics(aft).get(l, {}).get("auroc") if aft else None
                cells.append(f"{C.fmt(mb, 2)}→{C.fmt(ma, 2)}")
            md.append(f"| {STORY_RUNS[run]} | {l} | " + " | ".join(cells) + " |")
    out = a.out or a.report_dir / "nllb_stories.md"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print("->", out)


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs", type=Path, default=ROOT / "glide_runs",
                        help="glide_runs folder with the prepare-stories request and result files")
    common.add_argument("--report_dir", type=Path, default=ROOT / "analysis" / "robustness")
    common.add_argument("--story_runs", default="stories_full",
                        help="comma list of request folders to translate: stories_full (Gemma-4, the "
                             "paper's 1,050 per language) and/or stories_gpt (GPT-OSS)")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", parents=[common])
    sub.add_parser("assemble", parents=[common])
    p = sub.add_parser("compare", parents=[common])
    p.add_argument("--out", default=None, help="default <report_dir>/nllb_stories.md")
    a = ap.parse_args()
    {"prepare": prepare, "assemble": assemble, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
