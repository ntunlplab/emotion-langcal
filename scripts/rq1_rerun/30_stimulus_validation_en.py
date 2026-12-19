#!/usr/bin/env python3
"""RQ1 rerun, step 30: English agreement between the emotion directions from our stimuli
(outputs/) and from the GPT-OSS stimuli (outputs_gpt/) for the models with an English GPT
tree (Table tab:stimulus-validation-models): mean matched cosine, 95th percentile of the
mismatched cosines, nearest-neighbour count, and RSA, after removing each set's mean
direction, at the target layer (same estimators as scripts/c1_brighter/compare_human_skip.py).

    python scripts/rq1_rerun/30_stimulus_validation_en.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["Ministral-3-14B-Instruct-2512-BF16", "gemma-4-E4B-it", "gemma-4-E2B-it"]


def dirs(path, emos=None):
    pk = pickle.load(open(path, "rb"))
    emos = emos or sorted(pk["vectors"])
    v = np.stack([np.asarray(pk["vectors"][e], dtype=np.float64) for e in emos])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = v - v.mean(0)
    return emos, v / np.linalg.norm(v, axis=1, keepdims=True), pk["metadata"].get("baseline")


rows = []
for tag in MODELS:
    emos, a, ba = dirs(ROOT / "outputs/en/vectors" / tag / "emotion_vectors.pkl")
    _, b, bb = dirs(ROOT / "outputs_gpt/en/vectors" / tag / "emotion_vectors.pkl", emos)
    assert ba == bb == "topic_matched_neutral_narratives", (tag, ba, bb)
    C = a @ b.T; n = len(emos); iu = np.triu_indices(n, 1)
    rsa = np.corrcoef(rankdata(1 - (a @ a.T)[iu]), rankdata(1 - (b @ b.T)[iu]))[0, 1]
    rows.append({"model": tag, "cos": np.diag(C).mean(), "null95": np.percentile(C[~np.eye(n, dtype=bool)], 95),
                 "NN": f"{int((C.argmax(1) == np.arange(n)).sum())}/{n}", "RSA": rsa})
df = pd.DataFrame(rows)
out = ROOT / "analysis" / "rq1_rerun" / "topic_matched"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "stimulus_validation_en.csv", index=False)
print(df.round(3).to_string(index=False))
