#!/usr/bin/env python
"""Prong B: synthetic <-> human transfer of emotion geometry.

For each human dataset tree (EmpatheticDialogues situations, GoEmotions) and
each reader model, using the label subset the human set covers:

  B1 transfer (function):
    - vector scoring: trainonly emotion vectors from each source
      (gemma-set / gpt-set / human-set) classify each valid split
      (human + both synthetic sets restricted to the subset), per layer.
    - probes at the model's report layer: logistic probes trained on each
      source's train split, evaluated on all three valid splits (macro-F1).

  B2 geometry:
    - centered same-emotion cosine (+ different-emotion null) and RSA between
      each pair of sources' full-data vectors, per layer, on the subset.

Human trees were extracted with skip_first_n_tokens=0 (no prompt echo to skip)
while synthetic trees use skip=50 — cross-boundary transfer therefore also
spans this extraction offset, making positive transfer conservative.

Outputs: outputs/cross_generator/en/human/ (summary CSV + per-dataset figures).

Usage:
    python scripts/15_human_transfer.py
    python scripts/15_human_transfer.py --datasets ed --tags gemma-4-E4B-it
"""

import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import LabelEncoder

import _bootstrap  # noqa: F401
from src.common import PROJECT_ROOT, set_seed
from src.probing import evaluate_probe, preprocess_features, train_linear_probe
from src.scoring import project_onto_vectors_by_layer

DATASET_TREES = {"ed": "outputs_human_ed", "ge": "outputs_human_ge"}
DATASET_NAMES = {"ed": "EmpatheticDialogues", "ge": "GoEmotions"}
SOURCE_TREES = {"gemma": "outputs", "gpt": "outputs_gpt"}

DEFAULT_TAGS = [
    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "gemma-4-12B-it",
    "Ministral-3-14B-Instruct-2512-BF16",
]
# Report layers established in the prong A comparison (12b at its joint peak).
REPORT_LAYER = {
    "gemma-4-E2B-it": 7,
    "gemma-4-E4B-it": 12,
    "gemma-4-12B-it": 41,
    "Ministral-3-14B-Instruct-2512-BF16": 7,
}

C_GEMMA = "#2a78d6"
C_GPT = "#eb6834"
C_HUMAN = "#1baf7a"
C_INK2 = "#52514e"
C_NULL = "#a8a7a1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["ed", "ge"], choices=["ed", "ge"])
    p.add_argument("--tree_suffix", default="",
                   help="read outputs_human_<ds><suffix> and write human<suffix>/ (e.g. _skip1, "
                        "the trees re-extracted with the first token dropped from the pool)")
    p.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
    p.add_argument("--skip_probe", action="store_true")
    p.add_argument("--probe_C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_pickle(tree: str, tag: str, trainonly: bool) -> dict:
    suffix = ".trainonly" if trainonly else ""
    path = PROJECT_ROOT / tree / "en" / "vectors" / tag / f"emotion_vectors{suffix}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def load_split(tree: str, tag: str, split: str):
    d = PROJECT_ROOT / tree / "en" / "activations" / tag
    acts = np.load(d / f"activations.{split}.npy", mmap_mode="r")
    labels = json.load(open(d / f"labels.{split}.json"))
    return acts, labels


def stacked_subset(payload: dict, emotions: list[str]) -> np.ndarray:
    vecs = np.stack([np.asarray(payload["vectors_by_layer"][e], dtype=np.float32)
                     for e in emotions], axis=0)
    return vecs / np.clip(np.linalg.norm(vecs, axis=2, keepdims=True), 1e-8, None)


def centered(vecs: np.ndarray) -> np.ndarray:
    c = vecs - vecs.mean(axis=0, keepdims=True)
    return c / np.clip(np.linalg.norm(c, axis=2, keepdims=True), 1e-8, None)


def pair_geometry(v_a: np.ndarray, v_b: np.ndarray) -> dict:
    n_emotions, n_layers, _ = v_a.shape
    ca, cb = centered(v_a), centered(v_b)
    cross = np.einsum("elh,flh->lef", ca, cb)
    same = np.diagonal(cross, axis1=1, axis2=2)
    null = cross[:, ~np.eye(n_emotions, dtype=bool)]
    iu = np.triu_indices(n_emotions, k=1)
    rsa = np.empty(n_layers)
    for l in range(n_layers):
        rsa[l] = spearmanr((v_a[:, l, :] @ v_a[:, l, :].T)[iu],
                           (v_b[:, l, :] @ v_b[:, l, :].T)[iu]).statistic
    return {"same_mean": same.mean(axis=1), "null_mean": null.mean(axis=1),
            "null_p95": np.percentile(null, 95, axis=1), "rsa": rsa}


def score_acc(payload: dict, acts: np.ndarray, labels: list[str],
              emotions: list[str]) -> np.ndarray:
    """Per-layer top-1 accuracy restricted to rows whose label is in `emotions`."""
    keep = [i for i, l in enumerate(labels) if l in set(emotions)]
    acts = np.asarray(acts[keep], dtype=np.float32)
    kept_labels = [labels[i] for i in keep]
    transform = payload["activation_transform_by_layer"]
    sub_vectors = {e: payload["vectors_by_layer"][e] for e in emotions}
    scores, order = project_onto_vectors_by_layer(
        acts, sub_vectors,
        baseline_means=np.asarray(payload["baseline"]["means"], dtype=np.float32),
        emotion_labels=emotions,
        pca_components_by_layer=transform["neutral_pca_components_by_layer"])
    truth = np.array([order.index(l) for l in kept_labels])
    return (np.argmax(scores, axis=2) == truth[:, None]).mean(axis=0)


def probe_cells(trees: dict, tag: str, layer: int, emotions: list[str],
                C: float, seed: int) -> dict:
    """Train probe per source's train split, eval every source's valid split."""
    enc = LabelEncoder().fit(emotions)
    subset = set(emotions)
    data = {}
    for src, tree in trees.items():
        for split in ["train", "valid"]:
            acts, labels = load_split(tree, tag, split)
            keep = [i for i, l in enumerate(labels) if l in subset]
            data[(src, split)] = (
                np.asarray(acts[:, layer, :][keep], dtype=np.float32),
                enc.transform([labels[i] for i in keep]))
    out = {}
    for train_src in trees:
        X_tr, y_tr = data[(train_src, "train")]
        for eval_src in trees:
            X_te, y_te = data[(eval_src, "valid")]
            X_tr_p, X_te_p, _ = preprocess_features(X_tr, X_te,
                                                    feature_norm="standardize",
                                                    center="none")
            clf = train_linear_probe(X_tr_p, y_tr, C=C, seed=seed)
            out[f"{train_src}->{eval_src}"] = evaluate_probe(clf, X_te_p, y_te, enc)["macro_f1"]
    return out


def plot_dataset(ds: str, per_model: dict, out_path: Path) -> None:
    """One row per model: vector-scoring transfer curves onto the human valid set."""
    n = len(per_model)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), squeeze=False)
    for ax, (tag, d) in zip(axes[0], per_model.items()):
        x = np.arange(len(d["acc_human_from_human"]))
        ax.grid(True, color="#e4e3df", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.plot(x, d["acc_human_from_human"], color=C_HUMAN, linewidth=2,
                label="human vectors (within)")
        ax.plot(x, d["acc_human_from_gemma"], color=C_GEMMA, linewidth=2, linestyle="--",
                label="gemma-set vectors")
        ax.plot(x, d["acc_human_from_gpt"], color=C_GPT, linewidth=2, linestyle="--",
                label="gpt-set vectors")
        ax.axhline(d["chance"], color=C_NULL, linewidth=1)
        ax.axvline(d["layer"], color=C_INK2, linewidth=0.8, linestyle=":")
        ax.set_ylim(0, 1)
        ax.set_title(tag, fontsize=10)
        ax.set_xlabel("layer", color=C_INK2)
    axes[0][0].set_ylabel(f"top-1 acc on {DATASET_NAMES[ds]} valid")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"{DATASET_NAMES[ds]}: classifying HUMAN text with synthetic-derived emotion vectors",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = PROJECT_ROOT / "outputs" / "cross_generator" / "en" / f"human{args.tree_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for ds in args.datasets:
        human_tree = DATASET_TREES[ds] + args.tree_suffix
        per_model_plot = {}
        for tag in args.tags:
            try:
                h_full = load_pickle(human_tree, tag, trainonly=False)
                h_train = load_pickle(human_tree, tag, trainonly=True)
            except FileNotFoundError:
                print(f"[{ds}] {tag}: human artifacts missing, skipping")
                continue
            emotions = sorted(h_full["vectors_by_layer"].keys())
            chance = 1.0 / len(emotions)
            layer = REPORT_LAYER[tag]
            print(f"=== [{DATASET_NAMES[ds]}] {tag} — {len(emotions)} classes "
                  f"(chance {chance:.3f}), report layer L{layer} ===")

            g_full = load_pickle(SOURCE_TREES["gemma"], tag, trainonly=False)
            p_full = load_pickle(SOURCE_TREES["gpt"], tag, trainonly=False)
            g_train = load_pickle(SOURCE_TREES["gemma"], tag, trainonly=True)
            p_train = load_pickle(SOURCE_TREES["gpt"], tag, trainonly=True)

            # ---- B2 geometry ----
            v_h = stacked_subset(h_full, emotions)
            v_g = stacked_subset(g_full, emotions)
            v_p = stacked_subset(p_full, emotions)
            geo = {"gemma-human": pair_geometry(v_g, v_h),
                   "gpt-human": pair_geometry(v_p, v_h),
                   "gemma-gpt": pair_geometry(v_g, v_p)}
            for pair, gg in geo.items():
                print(f"  geometry {pair:12s} @L{layer}: same {gg['same_mean'][layer]:.3f} "
                      f"(null {gg['null_mean'][layer]:.3f}) RSA {gg['rsa'][layer]:.3f}")

            # ---- B1 vector-scoring transfer ----
            h_acts, h_labels = load_split(human_tree, tag, "valid")
            acc = {
                "acc_human_from_human": score_acc(h_train, h_acts, h_labels, emotions),
                "acc_human_from_gemma": score_acc(g_train, h_acts, h_labels, emotions),
                "acc_human_from_gpt": score_acc(p_train, h_acts, h_labels, emotions),
            }
            g_acts, g_labels = load_split(SOURCE_TREES["gemma"], tag, "valid")
            p_acts, p_labels = load_split(SOURCE_TREES["gpt"], tag, "valid")
            acc["acc_gemma_from_human"] = score_acc(h_train, g_acts, g_labels, emotions)
            acc["acc_gpt_from_human"] = score_acc(h_train, p_acts, p_labels, emotions)
            for k, v in acc.items():
                print(f"  scoring {k} @L{layer}: {v[layer]:.3f}")

            per_model_plot[tag] = {**{k: acc[k] for k in
                                      ["acc_human_from_human", "acc_human_from_gemma",
                                       "acc_human_from_gpt"]},
                                   "chance": chance, "layer": layer}

            # ---- B1 probes ----
            probe = {}
            if not args.skip_probe:
                probe = probe_cells({"gemma": SOURCE_TREES["gemma"],
                                     "gpt": SOURCE_TREES["gpt"],
                                     "human": human_tree},
                                    tag, layer, emotions, args.probe_C, args.seed)
                for k, v in sorted(probe.items()):
                    print(f"  probe {k}: {v:.3f}")

            row = {"dataset": ds, "model": tag, "n_classes": len(emotions),
                   "chance": chance, "layer": layer}
            for pair, gg in geo.items():
                key = pair.replace("-", "_")
                row[f"geo_same_{key}"] = float(gg["same_mean"][layer])
                row[f"geo_null_{key}"] = float(gg["null_mean"][layer])
                row[f"geo_rsa_{key}"] = float(gg["rsa"][layer])
                # layer-free summaries: peaks over depth (single-layer reporting
                # can be unfair when human/synthetic decodable bands differ)
                row[f"geo_same_max_{key}"] = float(np.max(gg["same_mean"]))
                row[f"geo_same_argmax_{key}"] = int(np.argmax(gg["same_mean"]))
                row[f"geo_rsa_max_{key}"] = float(np.max(gg["rsa"]))
                row[f"geo_rsa_argmax_{key}"] = int(np.argmax(gg["rsa"]))
            for k, v in acc.items():
                row[k] = float(v[layer])
            for k, v in probe.items():
                row[f"probe_{k.replace('->', '_to_')}"] = float(v)
            rows.append(row)

        if per_model_plot:
            plot_dataset(ds, per_model_plot, out_dir / f"{ds}.human_transfer.png")

    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "model"), k))
        with open(out_dir / "summary_human.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {out_dir / 'summary_human.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
