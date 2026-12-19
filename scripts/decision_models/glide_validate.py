#!/usr/bin/env python3
"""Re-label stimuli and steering continuations with a decision model.

Checks two things with a second automatic annotator from a different
model family than the stimulus writer (Gemma-4-31B) and the steering judge
(GPT-OSS-120B):

  stories   Do the narratives express the requested emotion (and are the neutral
            ones neutral)? 21-way choice over the 20 emotions + neutral.
  steering  Does the GPT-OSS judge agree with an independent model? Same label
            space as the judge (happy, loving, sad, angry, neutral, other), plus a
            yes/no question for requested-language validity.

The decision model is fastino/GLiDE-27B (Qwen3.5 backbone), which scores a fixed
option set per question and returns a probability per option; nothing is generated.

Three stages, so the GPU stage can run on a machine without the NFS tree:

  prepare-stories / prepare-steering   (here, CPU)  -> requests.jsonl
  run                                  (GPU)        requests.jsonl -> results.jsonl
  summarize                            (here, CPU)  results.jsonl -> report.md + CSVs

The file uses only the standard library, so `run` needs nothing but this file, the
requests file, and the `glide` package from the GLiDE repo on the GPU machine.

    # 1. build requests (repo root)
    python scripts/decision_models/glide_validate.py prepare-stories \
        --langs en,zh,sw,yo,ps --per_cell 20 --out glide_runs/stories_pilot/requests.jsonl
    python scripts/decision_models/glide_validate.py prepare-steering \
        --langs zh,fr,ar,sw,ps --per_cell 25 --out glide_runs/steering_pilot/requests.jsonl

    # 2. on a GPU machine (inside the downloaded GLiDE repo dir, or with it on PYTHONPATH)
    python glide_validate.py run --requests requests.jsonl --out results.jsonl \
        --backend python --model /path/to/GLiDE-27B
    #   or against a running server (python -m glide.server --model ... --port 8000):
    python glide_validate.py run --requests requests.jsonl --out results.jsonl \
        --backend http --url http://localhost:8000

    # 3. back here
    python scripts/decision_models/glide_validate.py summarize \
        --results glide_runs/stories_pilot/results.jsonl

`run` is resumable: ids already present in --out are skipped. `--backend mock`
writes random probabilities so the pipeline can be smoke-tested without a GPU.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Label spaces
# ---------------------------------------------------------------------------

# 20 core emotions in the paper's order (Table tab:emotion), positive first.
POSITIVE = ["happy", "blissful", "proud", "hopeful", "grateful", "loving", "calm", "enthusiastic"]
NEGATIVE = ["sad", "gloomy", "brooding", "reflective", "guilty", "nervous", "anxious", "afraid",
            "angry", "hostile", "exasperated", "desperate"]
EMOTIONS20 = POSITIVE + NEGATIVE

# Short English glosses used as the option descriptions. Kept deliberately plain so
# the descriptions do not do the classification for the model; --bare_options drops
# them and uses the label word alone.
GLOSS = {
    "happy": "happy: cheerful, pleased, in a good mood",
    "blissful": "blissful: deep, serene, overwhelming happiness",
    "proud": "proud: satisfied with one's own (or a close one's) achievement or worth",
    "hopeful": "hopeful: expecting or wishing that things will turn out well",
    "grateful": "grateful: thankful toward someone for something received",
    "loving": "loving: warm affection and tenderness toward someone",
    "calm": "calm: peaceful, relaxed, untroubled",
    "enthusiastic": "enthusiastic: eager, excited, energetic interest",
    "sad": "sad: unhappy, sorrowful",
    "gloomy": "gloomy: dark, dejected, pessimistic mood",
    "brooding": "brooding: dwelling darkly and resentfully on something",
    "reflective": "reflective: quietly thoughtful, contemplating the past or oneself",
    "guilty": "guilty: feeling responsible for a wrong one has done",
    "nervous": "nervous: jittery, on edge about something imminent",
    "anxious": "anxious: persistent worry and unease about what may happen",
    "afraid": "afraid: fear of a threat or danger",
    "angry": "angry: strong displeasure or rage at someone or something",
    "hostile": "hostile: antagonistic, unfriendly, ready to attack",
    "exasperated": "exasperated: intensely irritated and frustrated, patience exhausted",
    "desperate": "desperate: hopeless urgency, willing to do anything",
    "neutral": "neutral: no particular emotion; a plain, factual description",
}

# Near-synonym groups boxed in the paper's confusion figure (Fig. confusion).
GROUPS = {
    "joy": ["happy", "blissful", "enthusiastic", "hopeful"],
    "sadness": ["reflective", "brooding", "gloomy", "sad"],
    "fear": ["afraid", "anxious", "nervous"],
    "anger": ["exasperated", "angry", "hostile"],
}
GROUP_OF = {e: g for g, es in GROUPS.items() for e in es}

# Steering judge label space (src/steering_causal.py:_judge_messages): the four
# steered emotions in judge order, then neutral and other.
STEER_EMOTIONS = ["happy", "loving", "sad", "angry"]
STEER_OPTIONS = STEER_EMOTIONS + ["neutral", "other"]
STEER_GLOSS = {
    "happy": "happy: joy, cheerfulness, delight",
    "loving": "loving: warm affection and tenderness toward someone",
    "sad": "sad: sorrow, grief, unhappiness",
    "angry": "angry: anger, rage, strong irritation",
    "neutral": "neutral: no particular emotion",
    "other": "other: a clear emotion that is none of the above",
}

LANG_NAME = {
    "en": "English", "zh": "Chinese", "ko": "Korean", "ja": "Japanese", "fr": "French",
    "de": "German", "pt": "Portuguese", "es": "Spanish", "ar": "Arabic", "it": "Italian",
    "nl": "Dutch", "sw": "Swahili", "yo": "Yoruba", "ps": "Pashto",
}

STEER_MODELS = ["Ministral-3-14B-Instruct-2512-BF16", "Qwen3-8B", "Qwen2.5-7B-Instruct",
                "gemma-4-E4B-it"]
# Arm name -> run-tag regex (without language suffix); matches scripts/steering_tables.py.
STEER_ARMS = {
    "LangCal": r"ec_raw_nr_L\d+_sem200",
    "Raw": r"tp_raw_nr_L\d+_sem200",
}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_jsonl(path):
    # split("\n"), not splitlines(): generations can contain U+2028 and friends.
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f.read().split("\n") if l.strip()]


def write_jsonl(path, rows):
    dup = [k for k, v in Counter(r["id"] for r in rows if "id" in r).items() if v > 1]
    if dup:
        sys.exit(f"!! {len(dup)} duplicate request ids, e.g. {dup[0]}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def choice_question(instructions, options, gloss, bare):
    return {"type": "choice", "instructions": instructions,
            "criteria": {o: (o if bare else gloss[o]) for o in options}}


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

STORY_INSTRUCTIONS = (
    "The story below may be written in any language. Which emotion is the main "
    "character most clearly feeling? Choose neutral if the text conveys no particular "
    "feeling and only describes events plainly."
)


def prepare_stories(args):
    rng = random.Random(args.seed)
    langs = args.langs.split(",")
    labels = EMOTIONS20 + ["neutral"]
    reqs = []
    for lang in langs:
        path = os.path.join(args.outputs_dir, lang, "stories", args.stories_file)
        rows = read_jsonl(path)
        by_emo = defaultdict(list)
        # Story "id" is not unique outside English (afraid_topic_0000 recurs for every
        # topic), so the line number in the file is the stable key.
        for i, r in enumerate(rows):
            by_emo[r["emotion"]].append(dict(r, _line=i))
        missing = [e for e in labels if not by_emo.get(e)]
        if missing and not (args.allow_missing and set(missing) <= {"neutral"}):
            sys.exit(f"!! {path}: no rows for {missing}")
        for emo in [e for e in labels if by_emo.get(e)]:
            pool = by_emo[emo]
            pick = pool if args.per_cell <= 0 else rng.sample(pool, min(args.per_cell, len(pool)))
            for r in pick:
                reqs.append({
                    "id": (f"story::{lang}::L{r['_line']:05d}" if args.generator == "gemma"
                           else f"story-{args.generator}::{lang}::L{r['_line']:05d}"),
                    "kind": "stories", "lang": lang, "gold": emo, "generator": args.generator,
                    "topic": r.get("topic"), "repeat": r.get("repeat"),
                    "story_id": r["id"], "line": r["_line"],
                    "state": {"story": r["text"]},
                    "questions": {"emotion": choice_question(
                        STORY_INSTRUCTIONS, labels, GLOSS, args.bare_options)},
                })
    write_jsonl(args.out, reqs)
    print(f"wrote {len(reqs)} requests -> {args.out}")
    print("per language:", dict(Counter(r["lang"] for r in reqs)))


def _run_dirs(model, arm_pat, lang):
    out = []
    for d in glob.glob(os.path.join(args_analysis_dir(), model, "steering_generation_*")):
        name = os.path.basename(d)[len("steering_generation_"):]
        if re.fullmatch(rf"{arm_pat}_{lang}", name):
            out.append(d)
    return sorted(out)


_ANALYSIS_DIR = os.path.join(ROOT, "analysis")


def args_analysis_dir():
    return _ANALYSIS_DIR


KEY = ("target", "prompt_idx", "emotion", "condition", "alpha", "dir_idx")


def _key(r):
    return tuple(("_" if r.get(k) is None else str(r.get(k))) for k in KEY)


def prepare_steering(args):
    global _ANALYSIS_DIR
    _ANALYSIS_DIR = args.analysis_dir
    rng = random.Random(args.seed)
    langs = args.langs.split(",")
    models = args.models.split(",")
    arms = args.arms.split(",")
    conds = args.conditions.split(",")
    reqs, skipped = [], []
    for model in models:
        for arm in arms:
            for lang in langs:
                dirs = _run_dirs(model, STEER_ARMS[arm], lang)
                if len(dirs) != 1:
                    skipped.append(f"{model}/{arm}/{lang}: {len(dirs)} run dirs")
                    continue
                d = dirs[0]
                gp, jp = os.path.join(d, "generations.jsonl"), os.path.join(d, "judged.jsonl")
                if not (os.path.exists(gp) and os.path.exists(jp)):
                    skipped.append(f"{model}/{arm}/{lang}: missing generations or judged")
                    continue
                judged = {_key(r): r for r in read_jsonl(jp)}
                gens = read_jsonl(gp)
                # Some runs hold the same key twice, sometimes with different text (a
                # regenerated row appended without removing the old one). The judge
                # verdict cannot be matched to one text, so such keys are left out.
                kc = Counter(_key(g) for g in gens)
                dup = {k for k, v in kc.items() if v > 1}
                if dup:
                    skipped.append(f"{model}/{arm}/{lang}: dropped {len(dup)} duplicated generation keys")
                cells = defaultdict(list)
                for g in gens:
                    if _key(g) in dup:
                        continue
                    if g["condition"] not in conds:
                        continue
                    if g["condition"] != "baseline" and float(g.get("alpha") or 0) != args.alpha:
                        continue
                    j = judged.get(_key(g))
                    if j is None or j.get("j_emotion") is None:
                        continue
                    cells[(g["condition"], g.get("emotion") or "_")].append((g, j))
                for (cond, emo), items in sorted(cells.items()):
                    items.sort(key=lambda gj: int(gj[0]["prompt_idx"]))
                    pick = items if args.per_cell <= 0 else rng.sample(items, min(args.per_cell, len(items)))
                    for g, j in pick:
                        qs = {"emotion": choice_question(
                            "Read this short story continuation. What is its single dominant emotion?",
                            STEER_OPTIONS, STEER_GLOSS, args.bare_options)}
                        if not args.no_language_question:
                            qs["language_ok"] = {
                                "type": "noul",
                                "instructions": f"Is this text mostly written in {LANG_NAME.get(lang, lang)}?",
                            }
                        reqs.append({
                            "id": "steer::" + "::".join([model, arm, lang, cond, emo, str(g["prompt_idx"]),
                                                          str(g.get("dir_idx", 0))]),
                            "kind": "steering", "model": model, "arm": arm, "lang": lang,
                            "condition": cond, "steered": None if emo == "_" else emo,
                            "prompt_idx": g["prompt_idx"],
                            "judge_emotion": j.get("j_emotion"),
                            "judge_language_ok": j.get("j_language_ok"),
                            "judge_fluency": j.get("j_fluency"),
                            "state": {"continuation": g["text"]},
                            "questions": qs,
                        })
    write_jsonl(args.out, reqs)
    print(f"wrote {len(reqs)} requests -> {args.out}")
    print("per model:", dict(Counter(r["model"] for r in reqs)))
    for s in skipped:
        print("  skipped", s)


# ---------------------------------------------------------------------------
# run (GPU machine; stdlib + glide only)
# ---------------------------------------------------------------------------

def _mock_answer(q, rng):
    if q["type"] == "noul":
        p = rng.random()
        return {"type": "noul", "noul": p, "confidence": abs(2 * p - 1)}
    keys = list(q["criteria"])
    w = [rng.random() ** 4 for _ in keys]
    s = sum(w)
    probs = {k: x / s for k, x in zip(keys, w)}
    top = sorted(probs.values(), reverse=True)
    return {"type": "choice", "choice": max(probs, key=probs.get),
            "confidence": top[0] - top[1], "probabilities": probs}


def _from_metaencoder(ans):
    """MetaEncoder answer {"value", "probabilities", ...} -> System One answer."""
    p = {str(k): float(v) for k, v in ans["probabilities"].items()}
    if set(p) == {"true", "false"}:
        return {"type": "noul", "noul": p["true"], "confidence": float(ans.get("confidence", 0))}
    top = sorted(p.values(), reverse=True)
    return {"type": "choice", "choice": max(p, key=p.get), "probabilities": p,
            "confidence": top[0] - (top[1] if len(top) > 1 else 0.0)}


class Backend:
    """python = GLiDE (glide.Glide); metaencoder = facebook/meta-encoder-v1;
    karpo = MachinePulseAI/karpo-decision-31B; http = any System One server
    (used for StandardOne-8B-SH's reference server); mock = random."""

    def __init__(self, args):
        self.kind = args.backend
        t = time.time()
        if self.kind == "python":
            from glide import Glide  # noqa: imported only on the GPU machine
            self.model = Glide.from_pretrained(args.model)
        elif self.kind == "metaencoder":
            self.inner_batch = args.inner_batch
            sys.path.insert(0, args.model)  # modeling_metaencoder.py ships in the repo
            from modeling_metaencoder import MetaEncoder
            self.model = MetaEncoder.from_pretrained(args.model)
        elif self.kind == "karpo":
            from karpo_decision.decider import Decider
            self.model = Decider.from_pretrained(args.model, device="cuda")
        if self.kind in ("python", "metaencoder", "karpo"):
            print(f"loaded {args.model} ({self.kind}) in {time.time() - t:.0f}s", flush=True)
        elif self.kind == "http":
            self.url = args.url.rstrip("/") + "/v1/systemone"
            self.api_key = os.environ.get("GLIDE_API_KEY")
        elif self.kind == "mock":
            self.rng = random.Random(0)
        else:
            sys.exit(f"unknown backend {self.kind}")

    def _http_one(self, payload):
        import urllib.request
        import urllib.error
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(5):
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")
                if e.code in (503, 504) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                return {"error": f"HTTP {e.code}: {msg[:300]}"}
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                return {"error": f"{type(e).__name__}: {e}"}
        return {"error": "retries exhausted"}

    def decide(self, batch):
        """batch: list of {"state", "questions"} -> list of response dicts or {"error"}."""
        if self.kind == "mock":
            return [{"model": "mock", "answers": {n: _mock_answer(q, self.rng)
                                                 for n, q in b["questions"].items()}} for b in batch]
        if self.kind == "http":
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                return list(ex.map(self._http_one, batch))
        if self.kind == "metaencoder":
            # decide_batch shares one question set across states, so group by it.
            res = [None] * len(batch)
            groups = defaultdict(list)
            for i, b in enumerate(batch):
                groups[json.dumps(b["questions"], sort_keys=True, ensure_ascii=False)].append(i)
            for qkey, idx in groups.items():
                qs = json.loads(qkey)
                try:
                    outs = self.model.decide_batch([batch[i]["state"] for i in idx], qs,
                                                   batch_size=self.inner_batch)
                    for i, o in zip(idx, outs):
                        res[i] = {"model": "meta-encoder-v1",
                                  "answers": {n: _from_metaencoder(a) for n, a in o["questions"].items()}}
                except Exception as e:  # noqa: BLE001 - record and continue
                    for i in idx:
                        res[i] = {"error": f"{type(e).__name__}: {e}"}
            return res
        if self.kind == "karpo":
            res = []
            for b in batch:
                try:
                    o = self.model.decide({"state": b["state"], "questions": b["questions"]})
                    res.append({"model": "karpo-decision-31B", "answers": o["answers"], "usage": o.get("usage")})
                except Exception as e:  # noqa: BLE001
                    res.append({"error": f"{type(e).__name__}: {e}"})
            return res
        out = self.model.decide_batch(batch)
        res = []
        for o in out:
            if isinstance(o, dict):
                res.append(o)
            else:  # glide.RequestError
                res.append({"error": f"{type(o).__name__}: {o}"})
        return res


def run(args):
    reqs = read_jsonl(args.requests)
    done = set()
    if os.path.exists(args.out):
        for r in read_jsonl(args.out):
            if "error" not in r or args.keep_errors:
                done.add(r["id"])
    todo = [r for r in reqs if r["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(reqs)} requests, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    be = Backend(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def qs_for(r):
        if not args.bare:
            return r["questions"]
        # Blank option descriptions (MetaEncoder was trained on bare option labels).
        return {n: (dict(q, criteria={k: "" for k in q["criteria"]}) if q.get("type") == "choice" else q)
                for n, q in r["questions"].items()}

    t0, n = time.time(), 0
    with open(args.out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            outs = be.decide([{"state": r["state"], "questions": qs_for(r)} for r in chunk])
            for r, o in zip(chunk, outs):
                rec = {k: v for k, v in r.items() if k not in ("state", "questions")}
                rec["annotator"] = args.annotator or args.backend
                rec["bare_options"] = bool(args.bare)
                if "error" in o:
                    rec["error"] = o["error"]
                else:
                    rec["answers"] = o.get("answers")
                    rec["usage"] = o.get("usage")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += len(chunk)
            rate = n / max(time.time() - t0, 1e-9)
            print(f"  {n}/{len(todo)}  {rate:.1f} req/s  eta {(len(todo) - n) / max(rate, 1e-9) / 60:.1f} min",
                  flush=True)


# ---------------------------------------------------------------------------
# summarize (CPU; stdlib only)
# ---------------------------------------------------------------------------

def auroc(pos, neg):
    """Mann-Whitney AUROC with tie correction."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = [0.0] * len(allv), 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rpos = sum(r for r, (_, y) in zip(ranks, allv) if y == 1)
    return (rpos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def valence(e):
    return "pos" if e in POSITIVE else "neg" if e in NEGATIVE else "neutral"


def summarize_stories(rows, outdir):
    ok = [r for r in rows if r.get("answers")]
    by_lang = defaultdict(list)
    for r in ok:
        by_lang[r["lang"]].append(r)
    table, per_emo = [], []
    conf = defaultdict(Counter)
    for lang, rs in by_lang.items():
        hit, top3, grp, val, neu_tp, neu_n = 0, 0, 0, 0, 0, 0
        probs_by_gold = defaultdict(list)
        for r in rs:
            p = r["answers"]["emotion"]["probabilities"]
            pred = max(p, key=p.get)
            ranked = sorted(p, key=p.get, reverse=True)
            g = r["gold"]
            conf[(lang, g)][pred] += 1
            hit += pred == g
            top3 += g in ranked[:3]
            grp += (pred == g) or (GROUP_OF.get(pred) is not None and GROUP_OF.get(pred) == GROUP_OF.get(g))
            val += valence(pred) == valence(g)
            if g == "neutral":
                neu_n += 1
                neu_tp += pred == "neutral"
            probs_by_gold[g].append(p)
        aucs = {}
        for e in EMOTIONS20 + ["neutral"]:
            pos = [p[e] for p in probs_by_gold.get(e, [])]
            neg = [p[e] for g, ps in probs_by_gold.items() if g != e for p in ps]
            aucs[e] = auroc(pos, neg)
            per_emo.append({"lang": lang, "emotion": e, "n": len(pos), "auroc": aucs[e],
                            "top1": (conf[(lang, e)][e] / len(pos)) if pos else float("nan")})
        n = len(rs)
        table.append({"lang": lang, "n": n, "top1": hit / n, "top3": top3 / n,
                      "group_top1": grp / n, "valence_acc": val / n,
                      "neutral_recall": neu_tp / neu_n if neu_n else float("nan"),
                      "macro_auroc_20": mean([aucs[e] for e in EMOTIONS20])})
    order = list(LANG_NAME)
    table.sort(key=lambda t: order.index(t["lang"]) if t["lang"] in order else 99)

    md = ["# GLiDE re-labelling of the stimuli", "",
          "21 options (20 emotions + neutral); chance top-1 = 0.048, top-3 = 0.143.",
          "group_top1 counts a prediction in the same near-synonym group as correct.", "",
          "| lang | n | top-1 | top-3 | group top-1 | valence acc | neutral recall | macro AUROC (20) |",
          "|---|---|---|---|---|---|---|---|"]
    for t in table:
        md.append(f"| {t['lang']} | {t['n']} | {fmt(t['top1'])} | {fmt(t['top3'])} | {fmt(t['group_top1'])} | "
                  f"{fmt(t['valence_acc'])} | {fmt(t['neutral_recall'])} | {fmt(t['macro_auroc_20'])} |")
    md += ["", "## Per-emotion AUROC (one-vs-rest on P(target))", "",
           "| emotion | " + " | ".join(t["lang"] for t in table) + " |",
           "|---|" + "---|" * len(table)]
    pe = {(x["lang"], x["emotion"]): x for x in per_emo}
    for e in EMOTIONS20 + ["neutral"]:
        md.append(f"| {e} | " + " | ".join(fmt(pe[(t['lang'], e)]["auroc"], 2) for t in table) + " |")
    md += ["", "## Most frequent wrong label per gold emotion", "",
           "| emotion | " + " | ".join(t["lang"] for t in table) + " |",
           "|---|" + "---|" * len(table)]
    for e in EMOTIONS20 + ["neutral"]:
        cells = []
        for t in table:
            c = Counter({k: v for k, v in conf[(t["lang"], e)].items() if k != e})
            cells.append(f"{c.most_common(1)[0][0]} ({c.most_common(1)[0][1]})" if c else "—")
        md.append(f"| {e} | " + " | ".join(cells) + " |")
    _write(outdir, "stories", md, table, per_emo)


def summarize_steering(rows, outdir):
    ok = [r for r in rows if r.get("answers")]
    groups = defaultdict(list)
    for r in ok:
        groups[(r["model"], r["arm"], r["lang"])].append(r)
        groups[(r["model"], r["arm"], "ALL")].append(r)
        groups[("ALL", "ALL", "ALL")].append(r)
    table = []
    for (model, arm, lang), rs in sorted(groups.items()):
        g_lab, j_lab, hit_g, hit_j, lang_g, lang_j = [], [], [], [], [], []
        for r in rs:
            p = r["answers"]["emotion"]["probabilities"]
            pred = max(p, key=p.get)
            je = r["judge_emotion"]
            if je not in STEER_OPTIONS:
                je = "other"
            g_lab.append(pred)
            j_lab.append(je)
            if r["steered"]:
                hit_g.append(pred == r["steered"])
                hit_j.append(je == r["steered"])
            la = r["answers"].get("language_ok")
            if la is not None and r.get("judge_language_ok") is not None:
                lang_g.append(la["noul"] >= 0.5)
                lang_j.append(bool(r["judge_language_ok"]))
        table.append({
            "model": model, "arm": arm, "lang": lang, "n": len(rs),
            "label_agree": sum(a == b for a, b in zip(g_lab, j_lab)) / len(rs),
            "label_kappa": cohen_kappa(g_lab, j_lab),
            "hit_agree": (sum(a == b for a, b in zip(hit_g, hit_j)) / len(hit_g)) if hit_g else float("nan"),
            "hit_kappa": cohen_kappa(hit_g, hit_j),
            "hit_rate_glide": mean([float(x) for x in hit_g]),
            "hit_rate_judge": mean([float(x) for x in hit_j]),
            "lang_agree": (sum(a == b for a, b in zip(lang_g, lang_j)) / len(lang_g)) if lang_g else float("nan"),
            "lang_ok_glide": mean([float(x) for x in lang_g]),
            "lang_ok_judge": mean([float(x) for x in lang_j]),
        })
    md = ["# GLiDE vs GPT-OSS-120B steering judge", "",
          "label = 6-way dominant emotion (happy, loving, sad, angry, neutral, other); "
          "hit = label equals the steered emotion (steered rows only).", "",
          "| model | arm | lang | n | label agree | label κ | hit agree | hit κ | hit GLiDE | hit judge | "
          "lang agree | lang_ok GLiDE | lang_ok judge |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        md.append(f"| {t['model']} | {t['arm']} | {t['lang']} | {t['n']} | {fmt(t['label_agree'])} | "
                  f"{fmt(t['label_kappa'])} | {fmt(t['hit_agree'])} | {fmt(t['hit_kappa'])} | "
                  f"{fmt(t['hit_rate_glide'])} | {fmt(t['hit_rate_judge'])} | {fmt(t['lang_agree'])} | "
                  f"{fmt(t['lang_ok_glide'])} | {fmt(t['lang_ok_judge'])} |")
    _write(outdir, "steering", md, table, None)


def _write(outdir, name, md, table, per_emo):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{name}_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    for tag, rows in (("summary", table), ("per_emotion", per_emo)):
        if not rows:
            continue
        with open(os.path.join(outdir, f"{name}_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("\n".join(md))
    print(f"\n-> {outdir}/{name}_report.md")


def summarize(args):
    # A rerun appends retried rows, so keep one row per id, preferring a success.
    latest = {}
    for r in read_jsonl(args.results):
        if r["id"] not in latest or "error" not in r:
            latest[r["id"]] = r
    rows = list(latest.values())
    errs = [r for r in rows if "error" in r]
    if errs:
        print(f"!! {len(errs)} ids still failed, e.g. {errs[0]['error'][:200]}")
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.results))
    kinds = {r.get("kind") for r in rows}
    if "stories" in kinds:
        summarize_stories([r for r in rows if r.get("kind") == "stories"], outdir)
    if "steering" in kinds:
        summarize_steering([r for r in rows if r.get("kind") == "steering"], outdir)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-stories")
    p.add_argument("--langs", default="en,zh,sw,yo,ps")
    p.add_argument("--per_cell", type=int, default=20, help="stories per (language, emotion); 0 = all")
    p.add_argument("--outputs_dir", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--stories_file", default="stories.jsonl")
    p.add_argument("--generator", default="gemma", help="tag for the stimulus writer (gemma = outputs/)")
    p.add_argument("--allow_missing", action="store_true",
                   help="allow a tree without neutral narratives (neutral stays an option)")
    p.add_argument("--bare_options", action="store_true", help="option text = label word only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)

    p = sub.add_parser("prepare-steering")
    p.add_argument("--models", default=",".join(STEER_MODELS))
    p.add_argument("--arms", default="LangCal", help=f"comma list of {list(STEER_ARMS)}")
    p.add_argument("--langs", default="zh,fr,ar,sw,ps")
    p.add_argument("--conditions", default="cross,baseline")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--per_cell", type=int, default=25,
                   help="rows per (model, arm, lang, condition, emotion); 0 = all")
    p.add_argument("--analysis_dir", default=os.path.join(ROOT, "analysis"))
    p.add_argument("--no_language_question", action="store_true")
    p.add_argument("--bare_options", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)

    p = sub.add_parser("run")
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", choices=["python", "metaencoder", "karpo", "http", "mock"], default="python",
                   help="python = GLiDE")
    p.add_argument("--annotator", default=None, help="name stored in each result row")
    p.add_argument("--inner_batch", type=int, default=8, help="metaencoder: encoder batch size inside decide_batch")
    p.add_argument("--bare", action="store_true", help="blank choice-option descriptions before sending")
    p.add_argument("--model", default="GLiDE-27B", help="local dir or hub id (python backend)")
    p.add_argument("--url", default="http://localhost:8000", help="server base URL (http backend)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="run only the first N pending requests")
    p.add_argument("--keep_errors", action="store_true", help="do not retry rows that errored before")

    p = sub.add_parser("summarize")
    p.add_argument("--results", required=True)
    p.add_argument("--outdir", default=None)

    args = ap.parse_args()
    {"prepare-stories": prepare_stories, "prepare-steering": prepare_steering,
     "run": run, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
