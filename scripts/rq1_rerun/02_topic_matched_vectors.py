#!/usr/bin/env python3
"""RQ1 rerun, step 2: emotion vectors contrasted with the topic-matched neutral narratives
(the estimator of the paper's Section 3.1), at every layer, without denoising.

    v_{e,l} = (1/|T|) sum_t [ mean_k h_l(e,t,k) - mean_k h_l(neutral,t,k) ]

Emotional activations are the main-line ones (activations.{train,valid}.npy, all 100
topics, per-language offset N_l); neutral activations are activations.neutralnarr.npy from
step 1 (offset N^neu). Topics come from the story files via the row texts. The per-topic
means are averaged with equal weight per topic, so the estimator does not rely on the
design being balanced.

The existing emotion_vectors.pkl (neutral-sentence baseline, neutral-PCA denoised) is
renamed to emotion_vectors.sentence_denoised.pkl once, and the new vectors are written to
emotion_vectors.pkl in the same payload layout, so every reader of the default path picks
them up. Run per tree: EMOTION_OUTPUTS_DIR selects outputs/ or outputs_gpt/.

    python scripts/rq1_rerun/02_topic_matched_vectors.py --models all
    EMOTION_OUTPUTS_DIR=outputs_gpt python scripts/rq1_rerun/02_topic_matched_vectors.py --models all
"""
import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _bootstrap  # noqa: F401,E402
from src import OUTPUTS_DIR  # noqa: E402
from src.common import load_emotions_config  # noqa: E402

LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
TAGS = ["Ministral-3-14B-Instruct-2512-BF16", "Ministral-3-8B-Instruct-2512-BF16", "Qwen2.5-7B-Instruct",
        "Qwen2.5-3B-Instruct", "Qwen3-8B", "Qwen3-4B", "Qwen3-1.7B", "Qwen3-0.6B", "gemma-4-E4B-it",
        "gemma-4-E2B-it"]
CHUNK = 256


def topic_of(lang):
    """text -> topic. Story ids are not unique in zh/ko/ja/ar/ps (non-Latin topics slug to
    'topic', so 10,500 rows share 105 ids); the texts are unique and map to one topic each."""
    m = {}
    for path in (Path(OUTPUTS_DIR) / lang / "stories").glob("*.jsonl"):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if "text" in r and "topic" in r:
                    m[r["text"]] = r["topic"]
    return m


def class_topic_means(arr, labels, topics, keep):
    """-> {(label, topic): mean over rows (L, H)} for labels in keep, chunked over rows."""
    sums, counts = {}, {}
    for i0 in range(0, arr.shape[0], CHUNK):
        x = np.asarray(arr[i0:i0 + CHUNK], dtype=np.float64)
        for j in range(x.shape[0]):
            lab, top = labels[i0 + j], topics[i0 + j]
            if lab not in keep:
                continue
            key = (lab, top)
            if key in sums:
                sums[key] += x[j]
            else:
                sums[key] = x[j].copy()
            counts[key] = counts.get(key, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}, counts


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def one(tag, lang, emotions):
    """Write the vectors of one (model, language). Returns (min topics per emotion,
    neutral rows), or a string saying which input is missing."""
    d = Path(OUTPUTS_DIR) / lang / "activations" / tag
    vdir = Path(OUTPUTS_DIR) / lang / "vectors" / tag
    neu_path = d / "activations.neutralnarr.npy"
    needed = {
        "emotional activations (scripts/02_extract_activations.py)": d / "activations.train.npy",
        "neutral-narrative activations (scripts/rq1_rerun/01_extract_neutral_narratives.py)": neu_path,
        "step-03 payload (scripts/03_compute_vectors.py)": vdir / "emotion_vectors.pkl",
    }
    missing = [f"{what}: {path}" for what, path in needed.items() if not path.exists()]
    if missing:
        return "missing " + "; ".join(missing)
    t_of = topic_of(lang)
    emo_means, emo_counts = {}, {}
    for sp in ("train", "valid"):
        if not (d / f"activations.{sp}.npy").exists():
            print(f"WARNING {lang}/{tag}: no {sp} split, building the vectors without it", flush=True)
            continue
        texts = _load_json(d / f"texts.{sp}.json")
        labs = _load_json(d / f"labels.{sp}.json")
        unknown = [t for t in texts if t not in t_of]
        if unknown:
            raise SystemExit(f"{lang}/{tag}: {len(unknown)} {sp} texts are not in any story file of "
                             f"{Path(OUTPUTS_DIR) / lang / 'stories'}; re-extract or restore the stories")
        m, c = class_topic_means(np.load(d / f"activations.{sp}.npy", mmap_mode="r"), labs,
                                 [t_of[t] for t in texts], set(emotions))
        for k in m:
            if k in emo_means:      # a topic split across files would be merged by count
                n0, n1 = emo_counts[k], c[k]
                emo_means[k] = (emo_means[k] * n0 + m[k] * n1) / (n0 + n1)
                emo_counts[k] = n0 + n1
            else:
                emo_means[k], emo_counts[k] = m[k], c[k]
    ntexts = _load_json(d / "texts.neutralnarr.json")
    nlabs = _load_json(d / "labels.neutralnarr.json")
    unknown = [t for t in ntexts if t not in t_of]
    if unknown:
        raise SystemExit(f"{lang}/{tag}: {len(unknown)} neutral texts are not in "
                         f"{Path(OUTPUTS_DIR) / lang / 'stories' / 'neutral_narratives.jsonl'}")
    neu_means, neu_counts = class_topic_means(np.load(neu_path, mmap_mode="r"), nlabs,
                                              [t_of[t] for t in ntexts], {"neutral"})
    neu_by_topic = {t: v for (_, t), v in neu_means.items()}
    raw = {}
    for e in emotions:
        emo_topics = {t for (lab, t) in emo_means if lab == e}
        if not emo_topics:
            raise SystemExit(f"{lang}/{tag}: no activations for emotion '{e}'")
        unpaired = sorted(emo_topics - set(neu_by_topic))
        if unpaired:
            print(f"WARNING {lang}/{tag}: emotion '{e}' has {len(unpaired)} topic(s) without "
                  f"neutral narratives, dropped: {unpaired[:3]}", flush=True)
        tops = sorted(emo_topics & set(neu_by_topic))
        if not tops:
            raise SystemExit(f"{lang}/{tag}: emotion '{e}' shares no topic with the neutral narratives")
        raw[e] = np.mean([emo_means[(e, t)] - neu_by_topic[t] for t in tops], axis=0)   # (L, H)
    n_topics = {e: sum(1 for (lab, t) in emo_means if lab == e and t in neu_by_topic) for e in emotions}
    with open(vdir / "emotion_vectors.pkl", "rb") as f:
        old = pickle.load(f)
    if old["metadata"].get("baseline") == "topic_matched_neutral_narratives":
        bak_meta = old["metadata"]
    else:
        bak = vdir / "emotion_vectors.sentence_denoised.pkl"
        if not bak.exists():
            os.replace(vdir / "emotion_vectors.pkl", bak)
        bak_meta = old["metadata"]
    L = int(bak_meta["target_layer"])
    unit = {e: raw[e] / np.linalg.norm(raw[e], axis=1, keepdims=True) for e in emotions}
    payload = {
        "vectors": {e: unit[e][L].astype(np.float32) for e in emotions},
        "raw_vectors": {e: raw[e][L].astype(np.float32) for e in emotions},
        "vectors_by_layer": {e: unit[e].astype(np.float32) for e in emotions},
        "raw_vectors_by_layer": {e: raw[e].astype(np.float32) for e in emotions},
        "layers": list(range(raw[emotions[0]].shape[0])),
        "baseline": {"type": "topic_matched_neutral_narratives",
                     "means": np.mean(list(neu_by_topic.values()), axis=0).astype(np.float32)},
        "activation_transform": {"version": 1, "kind": "none"},
        "activation_transform_by_layer": {"version": 1, "kind": "none"},
        "metadata": {**{k: bak_meta[k] for k in ("model_id", "target_layer", "hidden_dim", "n_layers", "variant",
                                                 "scale", "family") if k in bak_meta},
                     "emotions": emotions, "baseline": "topic_matched_neutral_narratives",
                     "denoising_enabled": False, "vector_suffix": None, "activation_suffix": None,
                     "neutral_activations": str(neu_path), "topics_per_emotion": n_topics,
                     "neutral_rows": int(sum(neu_counts.values())),
                     "created": datetime.now().isoformat(timespec="seconds"),
                     "script": "scripts/rq1_rerun/02_topic_matched_vectors.py"},
    }
    with open(vdir / "emotion_vectors.pkl", "wb") as f:
        pickle.dump(payload, f)
    return min(n_topics.values()), int(sum(neu_counts.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--languages", nargs="+", default=LANGS)
    a = p.parse_args()
    emotions = sorted(load_emotions_config()["core_20"])
    explicit = a.models != ["all"]
    tags = a.models if explicit else TAGS
    n_written, skipped = 0, []
    for tag in tags:
        for lang in a.languages:
            r = one(tag, lang, emotions)
            if isinstance(r, str):
                skipped.append(f"{lang}/{tag}: {r}")
                continue
            n_written += 1
            print(f"{OUTPUTS_DIR.name}/{lang}/{tag}: topics per emotion >= {r[0]}, neutral rows {r[1]}", flush=True)
    # With --models all, absent models are expected; an explicitly named model
    # should have every requested language.
    for msg in skipped:
        print(("WARNING skipped " if explicit else "skipped ") + msg, flush=True)
    if n_written == 0:
        raise SystemExit("no vectors written")
    if explicit and skipped:
        raise SystemExit(f"{len(skipped)} requested (model, language) pairs were skipped")


if __name__ == "__main__":
    main()
