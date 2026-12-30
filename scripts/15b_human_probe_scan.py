#!/usr/bin/env python
"""Prong B follow-up: layer-fair, domain-centered probe transfer scan.

Evaluating at the synthetic report layers is unfair to human text, whose
decodable band can sit at other depths. This script (Table 14):

  1. scans a coarse layer grid for probe macro-F1 in the directions
     human->human and gemma->human, under both center=none and
     center=language_mean (each domain centered by its own mean — the same
     offset-removal used by the cross-lingual probing track);
  2. picks, per model, the HUMAN-WITHIN peak layer (selection never sees the
     transfer numbers);
  3. reports the full 3x3 probe matrix (gemma/gpt/human) at that layer with
     both centerings, full optimizer budget.

Usage:
    python scripts/15b_human_probe_scan.py --tree_suffix _skip1      # Table 14 (Ministral-3 14B)
    python scripts/15b_human_probe_scan.py --datasets ed --tags gemma-4-E4B-it
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

import _bootstrap  # noqa: F401
from src.common import PROJECT_ROOT, set_seed
from src.probing import evaluate_probe, preprocess_features, train_linear_probe

DATASET_TREES = {"ed": "outputs_human_ed", "ge": "outputs_human_ge"}
SOURCE_TREES = {"gemma": "outputs", "gpt": "outputs_gpt"}
DEFAULT_TAGS = [
    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "Ministral-3-14B-Instruct-2512-BF16",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["ed", "ge"], choices=["ed", "ge"])
    p.add_argument("--tree_suffix", default="",
                   help="read outputs_human_<ds><suffix> and write human<suffix>/ (e.g. _skip1, "
                        "the trees re-extracted with the first token dropped from the pool)")
    p.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
    p.add_argument("--layer_stride", type=int, default=3)
    p.add_argument("--scan_max_iter", type=int, default=300)
    p.add_argument("--final_max_iter", type=int, default=2000)
    p.add_argument("--probe_C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_layer(tree: str, tag: str, split: str, layer: int, subset: set,
               enc: LabelEncoder):
    d = PROJECT_ROOT / tree / "en" / "activations" / tag
    acts = np.load(d / f"activations.{split}.npy", mmap_mode="r")
    labels = json.load(open(d / f"labels.{split}.json"))
    keep = [i for i, l in enumerate(labels) if l in subset]
    X = np.asarray(acts[:, layer, :][keep], dtype=np.float32)
    y = enc.transform([labels[i] for i in keep])
    return X, y


def probe_f1(X_tr, y_tr, X_te, y_te, enc, center, C, seed, max_iter):
    X_tr_p, X_te_p, _ = preprocess_features(X_tr, X_te, feature_norm="standardize",
                                            center=center)
    clf = train_linear_probe(X_tr_p, y_tr, C=C, seed=seed, max_iter=max_iter)
    return evaluate_probe(clf, X_te_p, y_te, enc)["macro_f1"]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = PROJECT_ROOT / "outputs" / "cross_generator" / "en" / f"human{args.tree_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    scan_rows, final_rows = [], []

    for ds in args.datasets:
        human_tree = DATASET_TREES[ds] + args.tree_suffix
        for tag in args.tags:
            hdir = PROJECT_ROOT / human_tree / "en" / "activations" / tag
            if not (hdir / "activations.train.npy").exists():
                print(f"[{ds}] {tag}: missing, skipping")
                continue
            labels_all = json.load(open(hdir / "labels.train.json"))
            emotions = sorted(set(labels_all))
            subset = set(emotions)
            enc = LabelEncoder().fit(emotions)
            chance = 1.0 / len(emotions)
            n_layers = np.load(hdir / "activations.train.npy", mmap_mode="r").shape[1]
            grid = sorted(set(list(range(0, n_layers, args.layer_stride)) + [n_layers - 1]))
            print(f"=== [{ds}] {tag}: {len(emotions)} classes (chance {chance:.3f}), "
                  f"{n_layers} layers, scan {len(grid)} pts ===")

            # ---- scan: human->human and gemma->human, both centerings ----
            curves = {("hh", c): [] for c in ("none", "language_mean")}
            curves.update({("gh", c): [] for c in ("none", "language_mean")})
            for L in grid:
                Xh_tr, yh_tr = load_layer(human_tree, tag, "train", L, subset, enc)
                Xh_va, yh_va = load_layer(human_tree, tag, "valid", L, subset, enc)
                Xg_tr, yg_tr = load_layer(SOURCE_TREES["gemma"], tag, "train", L, subset, enc)
                for c in ("none", "language_mean"):
                    curves[("hh", c)].append(probe_f1(Xh_tr, yh_tr, Xh_va, yh_va, enc,
                                                      c, args.probe_C, args.seed,
                                                      args.scan_max_iter))
                    curves[("gh", c)].append(probe_f1(Xg_tr, yg_tr, Xh_va, yh_va, enc,
                                                      c, args.probe_C, args.seed,
                                                      args.scan_max_iter))
                scan_rows.append({"dataset": ds, "model": tag, "layer": L,
                                  **{f"{k}_{c}": curves[(k, c)][-1]
                                     for k in ("hh", "gh") for c in ("none", "language_mean")}})
            for (k, c), vals in curves.items():
                peak = grid[int(np.argmax(vals))]
                print(f"  scan {k}/{c}: peak {max(vals):.3f} @L{peak}")

            # ---- pick layer by human-within (center=none) peak ----
            L_star = grid[int(np.argmax(curves[("hh", "none")]))]
            print(f"  chosen layer (human-within peak): L{L_star}")

            # ---- full 3x3 at L_star, both centerings ----
            trees = {"gemma": SOURCE_TREES["gemma"], "gpt": SOURCE_TREES["gpt"],
                     "human": human_tree}
            data = {src: {split: load_layer(tree, tag, split, L_star, subset, enc)
                          for split in ("train", "valid")}
                    for src, tree in trees.items()}
            for c in ("none", "language_mean"):
                row = {"dataset": ds, "model": tag, "layer": L_star, "center": c,
                       "n_classes": len(emotions), "chance": chance}
                for tr_src in trees:
                    X_tr, y_tr = data[tr_src]["train"]
                    for te_src in trees:
                        X_te, y_te = data[te_src]["valid"]
                        f1 = probe_f1(X_tr, y_tr, X_te, y_te, enc, c,
                                      args.probe_C, args.seed, args.final_max_iter)
                        row[f"{tr_src}_to_{te_src}"] = f1
                        print(f"  final[{c}] {tr_src}->{te_src} @L{L_star}: {f1:.3f}")
                final_rows.append(row)

    if not final_rows:
        raise SystemExit("no human activations found for the requested datasets and tags; run "
                         "scripts/c1_brighter/run_human_extract_skip1.sh first")
    with open(out_dir / "probe_scan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        w.writeheader(); w.writerows(scan_rows)
    with open(out_dir / "probe_final_fair.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(final_rows[0].keys()))
        w.writeheader(); w.writerows(final_rows)
    print(f"\nWrote {out_dir / 'probe_scan.csv'} and {out_dir / 'probe_final_fair.csv'}")


if __name__ == "__main__":
    main()
