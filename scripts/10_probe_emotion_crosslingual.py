#!/usr/bin/env python
"""Instance-level cross-language emotion probing."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler, normalize

from src.common import (
    SUPPORTED_LANGUAGES,
    get_model_families,
    resolve_emotions,
    resolve_model_id,
    sanitize_artifact_suffix,
    set_seed,
    setup_logging,
    short_model_tag,
)
from src.probing import (
    compute_relative_depth,
    encode_labels,
    evaluate_probe,
    load_split_data,
    safe_dump_joblib,
    safe_write_csv,
    safe_write_json,
    train_linear_probe,
)


logger = logging.getLogger("scripts.10_probe_emotion_crosslingual")


@dataclass
class SplitData:
    X: np.ndarray
    labels: list[str]
    metadata: pd.DataFrame
    indices: np.ndarray

    @property
    def n_examples(self) -> int:
        return len(self.labels)


@dataclass
class PreprocessorState:
    feature_norm: str
    center: str
    train_center_mean: np.ndarray | None
    scaler: StandardScaler | None


def parse_csv_arg(value: str | None) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_layers(value: str, n_layers: int) -> list[int]:
    if value.strip().lower() == "all":
        return list(range(n_layers))
    layers = [int(part.strip()) for part in value.split(",") if part.strip()]
    bad = [layer for layer in layers if layer < 0 or layer >= n_layers]
    if bad:
        raise ValueError(f"Layer(s) out of range for n_layers={n_layers}: {bad}")
    return list(dict.fromkeys(layers))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="llama", choices=get_model_families())
    p.add_argument("--scale", default=None)
    p.add_argument("--variant", default=None)
    p.add_argument("--languages", default="en,zh,ko")
    p.add_argument("--mode", default="mvp", choices=["mvp", "full", "custom"])
    p.add_argument("--train_languages", default=None)
    p.add_argument("--test_languages", default=None)
    p.add_argument("--layers", default="all")
    p.add_argument("--feature_norm", default="standardize")
    p.add_argument("--center", default="none")
    p.add_argument("--classifier", default="logistic", choices=["logistic"])
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_iter", type=int, default=2000)
    p.add_argument("--outputs_dir", default="outputs")
    save_group = p.add_mutually_exclusive_group()
    save_group.add_argument("--save_probes", dest="save_probes", action="store_true")
    save_group.add_argument("--no_save_probes", dest="save_probes", action="store_false")
    p.set_defaults(save_probes=False)
    p.add_argument(
        "--reuse_probes",
        action="store_true",
        help=(
            "Resume mode: reuse any probe already saved under probes/ + preprocessors/ "
            "instead of retraining it, and train only the missing conditions (e.g. a "
            "newly added train language). Implies --save_probes so new probes persist. "
            "A cached probe is reused only when its label set and training "
            "hyperparameters (classifier/C/seed/max_iter) match the current run."
        ),
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--allow_missing", action="store_true")
    p.add_argument("--emotions", default="core20")
    p.add_argument("--model_tag_override", default=None)
    p.add_argument(
        "--run_tag",
        default=None,
        help=(
            "Optional tag suffixed onto the four aggregate outputs (results_layerwise, "
            "results_best_by_train_test, per_emotion_metrics, run_config) so parallel "
            "runs sharing one probing/ dir do not clobber each other. Per-condition "
            "files (probes/predictions/confusion_matrices) are already train/center-"
            "stamped. Used by scripts/run_probe_parallel.py."
        ),
    )
    p.add_argument(
        "--shuffle_train_labels",
        action="store_true",
        help="Sanity-check option: train on a seeded permutation of train labels.",
    )
    return p.parse_args(argv)


def resolve_model_tag(args: argparse.Namespace) -> str:
    if args.model_tag_override:
        return str(args.model_tag_override)
    if not args.scale or not args.variant:
        raise ValueError("Provide --scale and --variant unless --model_tag_override is set.")
    cfg = resolve_model_id(args.scale, args.variant, args.family)
    return short_model_tag(cfg["hf_id"])


def resolve_language_sets(args: argparse.Namespace) -> tuple[list[str], list[str], list[str]]:
    languages = parse_csv_arg(args.languages)
    if not languages:
        raise ValueError("--languages must contain at least one language.")
    unknown = [lang for lang in languages if lang not in SUPPORTED_LANGUAGES]
    if unknown:
        raise ValueError(f"Unsupported language(s) {unknown}; expected {SUPPORTED_LANGUAGES}")

    if args.mode == "mvp":
        train_languages = parse_csv_arg(args.train_languages) or ["en"]
        test_languages = parse_csv_arg(args.test_languages) or languages
    elif args.mode == "full":
        train_languages = languages
        test_languages = languages
    else:
        train_languages = parse_csv_arg(args.train_languages)
        test_languages = parse_csv_arg(args.test_languages)
        if not train_languages or not test_languages:
            raise ValueError("mode=custom requires --train_languages and --test_languages.")

    for label, selected in (("train_languages", train_languages), ("test_languages", test_languages)):
        unknown = [lang for lang in selected if lang not in SUPPORTED_LANGUAGES]
        if unknown:
            raise ValueError(f"Unsupported {label} {unknown}; expected {SUPPORTED_LANGUAGES}")
    return languages, train_languages, test_languages


def filter_split_data(
    X: np.ndarray,
    labels: list[str],
    metadata: pd.DataFrame,
    requested_emotions: Sequence[str],
) -> SplitData:
    requested = set(requested_emotions)
    mask = np.asarray([label in requested for label in labels], dtype=bool)
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValueError(
            "No examples remain after filtering to requested emotions "
            f"{list(requested_emotions)}."
        )
    filtered_labels = [labels[idx] for idx in indices]
    filtered_metadata = metadata.iloc[indices].reset_index(drop=True)
    return SplitData(X=X, labels=filtered_labels, metadata=filtered_metadata, indices=indices)


def load_required_data(
    *,
    languages: Sequence[str],
    train_languages: Sequence[str],
    test_languages: Sequence[str],
    model_tag: str,
    outputs_dir: str | Path,
    requested_emotions: Sequence[str],
    allow_missing: bool,
) -> tuple[dict[str, SplitData], dict[str, SplitData], list[dict[str, str]]]:
    train_data: dict[str, SplitData] = {}
    test_data: dict[str, SplitData] = {}
    skipped: list[dict[str, str]] = []

    needed_languages = list(dict.fromkeys([*languages, *train_languages, *test_languages]))
    for lang in needed_languages:
        if lang in train_languages:
            try:
                X, labels, metadata = load_split_data(lang, model_tag, "train", outputs_dir)
                train_data[lang] = filter_split_data(X, labels, metadata, requested_emotions)
            except FileNotFoundError as exc:
                if not allow_missing:
                    raise
                skipped.append({"language": lang, "split": "train", "reason": str(exc)})
                logger.warning("Skipping missing train data for %s: %s", lang, exc)
        if lang in test_languages:
            try:
                X, labels, metadata = load_split_data(lang, model_tag, "valid", outputs_dir)
                test_data[lang] = filter_split_data(X, labels, metadata, requested_emotions)
            except FileNotFoundError as exc:
                if not allow_missing:
                    raise
                skipped.append({"language": lang, "split": "valid", "reason": str(exc)})
                logger.warning("Skipping missing valid data for %s: %s", lang, exc)

    if not train_data:
        raise ValueError("No training languages are available after loading data.")
    if not test_data:
        raise ValueError("No test languages are available after loading data.")
    return train_data, test_data, skipped


def infer_activation_shape(*datasets: dict[str, SplitData]) -> tuple[int, int]:
    shapes: list[tuple[str, tuple[int, ...]]] = []
    for data in datasets:
        for lang, split_data in data.items():
            shapes.append((lang, tuple(split_data.X.shape)))
    if not shapes:
        raise ValueError("No activation arrays loaded.")
    n_layers = int(shapes[0][1][1])
    hidden_dim = int(shapes[0][1][2])
    mismatched = [
        (lang, shape) for lang, shape in shapes if int(shape[1]) != n_layers or int(shape[2]) != hidden_dim
    ]
    if mismatched:
        raise ValueError(
            f"Activation layer/hidden dimensions disagree. Expected (*,{n_layers},{hidden_dim}); "
            f"mismatches: {mismatched}"
        )
    return n_layers, hidden_dim


def layer_matrix(split_data: SplitData, layer: int) -> np.ndarray:
    return np.asarray(split_data.X[split_data.indices, layer, :], dtype=np.float64)


def fit_preprocessor(
    X_train: np.ndarray,
    feature_norm: str,
    center: str,
) -> tuple[np.ndarray, PreprocessorState]:
    if feature_norm not in {"none", "standardize", "l2", "standardize_l2"}:
        raise ValueError(f"Unsupported feature_norm: {feature_norm}")
    if center not in {"none", "train_mean", "language_mean"}:
        raise ValueError(f"Unsupported center: {center}")

    X_proc = np.asarray(X_train, dtype=np.float64)
    train_mean = None
    if center != "none":
        train_mean = X_proc.mean(axis=0)
        X_proc = X_proc - train_mean

    scaler = None
    if feature_norm in {"standardize", "standardize_l2"}:
        scaler = StandardScaler()
        X_proc = scaler.fit_transform(X_proc)

    if feature_norm in {"l2", "standardize_l2"}:
        X_proc = normalize(X_proc, norm="l2", axis=1)

    return X_proc, PreprocessorState(
        feature_norm=feature_norm,
        center=center,
        train_center_mean=train_mean,
        scaler=scaler,
    )


def transform_with_preprocessor(
    X: np.ndarray,
    state: PreprocessorState,
    *,
    is_train_language: bool,
) -> np.ndarray:
    X_proc = np.asarray(X, dtype=np.float64)
    if state.center == "train_mean":
        if state.train_center_mean is None:
            raise ValueError("train_mean centering requested but train_center_mean is missing.")
        X_proc = X_proc - state.train_center_mean
    elif state.center == "language_mean":
        if is_train_language:
            if state.train_center_mean is None:
                raise ValueError("language_mean centering requested but train_center_mean is missing.")
            X_proc = X_proc - state.train_center_mean
        else:
            X_proc = X_proc - X_proc.mean(axis=0)

    if state.scaler is not None:
        X_proc = state.scaler.transform(X_proc)

    if state.feature_norm in {"l2", "standardize_l2"}:
        X_proc = normalize(X_proc, norm="l2", axis=1)

    return X_proc


def condition_name(train_lang: str, layer: int, feature_norm: str, center: str) -> str:
    return f"train-{train_lang}_layer-{layer}_norm-{feature_norm}_center-{center}"


def pair_condition_name(
    train_lang: str,
    test_lang: str,
    layer: int,
    feature_norm: str,
    center: str,
) -> str:
    return (
        f"train-{train_lang}_test-{test_lang}_layer-{layer}"
        f"_norm-{feature_norm}_center-{center}"
    )


def load_saved_probe(
    output_dir: Path,
    stem: str,
) -> tuple[Any, PreprocessorState, list[str], dict[str, Any]] | None:
    """Load a probe + preprocessor previously written with --save_probes.

    Returns (clf, preprocessor_state, label_classes, train_meta), or None when
    either artifact is absent, unreadable, or predates the resume metadata —
    the caller then trains the condition from scratch.
    """
    probe_path = output_dir / "probes" / f"{stem}.joblib"
    pre_path = output_dir / "preprocessors" / f"{stem}.joblib"
    if not probe_path.exists() or not pre_path.exists():
        return None
    try:
        clf = joblib.load(probe_path)
        saved = joblib.load(pre_path)
    except Exception as exc:  # noqa: BLE001 - a corrupt cache must not abort the run
        logger.warning("Could not load cached probe %s (%s); will retrain.", stem, exc)
        return None
    if not isinstance(saved, dict) or "label_classes" not in saved:
        logger.warning("Cached preprocessor %s predates --reuse_probes; will retrain.", stem)
        return None
    state = PreprocessorState(
        feature_norm=saved["feature_norm"],
        center=saved["center"],
        train_center_mean=saved.get("train_center_mean"),
        scaler=saved.get("scaler"),
    )
    return clf, state, list(saved["label_classes"]), dict(saved.get("train_meta", {}))


def probe_cache_is_compatible(
    saved_classes: list[str],
    saved_meta: dict[str, Any],
    label_classes: list[str],
    args: argparse.Namespace,
) -> bool:
    """A cached probe is safe to reuse only when its label set and training
    hyperparameters match the current run; otherwise its predictions would not
    correspond to this run's encoding/objective."""
    if list(saved_classes) != list(label_classes):
        return False
    expected = {
        "classifier": args.classifier,
        "C": args.C,
        "seed": args.seed,
        "max_iter": args.max_iter,
    }
    for key, value in expected.items():
        if key in saved_meta and saved_meta[key] != value:
            return False
    return True


def write_predictions(
    path: Path,
    metadata: pd.DataFrame,
    y_test: np.ndarray,
    eval_result: dict[str, Any],
    label_classes: np.ndarray,
) -> None:
    y_pred = np.asarray(eval_result["y_pred"])
    y_prob = eval_result.get("y_prob")
    pred_labels = label_classes[y_pred]
    true_labels = label_classes[y_test]
    if y_prob is None:
        prob_true = np.full(len(y_test), np.nan)
        prob_pred = np.full(len(y_test), np.nan)
        margin = np.full(len(y_test), np.nan)
    else:
        row_idx = np.arange(len(y_test))
        prob_true = y_prob[row_idx, y_test]
        prob_pred = y_prob[row_idx, y_pred]
        if y_prob.shape[1] == 1:
            margin = y_prob[:, 0]
        else:
            top2 = np.partition(y_prob, -2, axis=1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]

    out = pd.DataFrame(
        {
            "row_idx": metadata["row_idx"].to_numpy(),
            "language": metadata["language"].to_numpy(),
            "split": metadata["split"].to_numpy(),
            "emotion_true": true_labels,
            "emotion_pred": pred_labels,
            "correct": pred_labels == true_labels,
            "topic": metadata["topic"].to_numpy(),
            "repeat": metadata["repeat"].to_numpy(),
            "text": metadata["text"].to_numpy(),
            "prob_true": prob_true,
            "prob_pred": prob_pred,
            "margin": margin,
        }
    )
    safe_write_csv(path, out)


def build_best_results(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()
    best_rows = []
    group_cols = ["train_language", "test_language", "feature_norm", "center"]
    for _key, group in results_df.groupby(group_cols, sort=True):
        best = group.sort_values(
            ["macro_f1", "accuracy", "layer"],
            ascending=[False, False, True],
        ).iloc[0]
        best_rows.append(
            {
                "model_tag": best["model_tag"],
                "train_language": best["train_language"],
                "test_language": best["test_language"],
                "feature_norm": best["feature_norm"],
                "center": best["center"],
                "best_layer": int(best["layer"]),
                "best_relative_depth": float(best["relative_depth"]),
                "best_accuracy": float(best["accuracy"]),
                "best_macro_f1": float(best["macro_f1"]),
                "best_weighted_f1": float(best["weighted_f1"]),
                "best_balanced_accuracy": float(best["balanced_accuracy"]),
                "chance_accuracy": 1.0 / float(best["n_classes"]),
            }
        )
    best_df = pd.DataFrame(best_rows)
    self_scores = {
        (row.train_language, row.feature_norm, row.center): row.best_macro_f1
        for row in best_df.itertuples(index=False)
        if row.train_language == row.test_language
    }
    gaps = []
    for row in best_df.itertuples(index=False):
        self_score = self_scores.get((row.train_language, row.feature_norm, row.center), np.nan)
        gaps.append(float(self_score - row.best_macro_f1) if pd.notna(self_score) else np.nan)
    best_df["transfer_gap_macro_f1"] = gaps
    return best_df


def run_probe_experiment(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    model_tag = resolve_model_tag(args)
    languages, train_languages, test_languages = resolve_language_sets(args)
    feature_norms = parse_csv_arg(args.feature_norm) or ["standardize"]
    centers = parse_csv_arg(args.center) or ["none"]
    requested_emotions = resolve_emotions(args.emotions)

    reuse_probes = bool(args.reuse_probes)
    # Resume mode must persist newly trained probes, otherwise the next
    # incremental run has nothing to reuse.
    save_probes = bool(args.save_probes or reuse_probes)
    if reuse_probes and args.shuffle_train_labels:
        raise ValueError("--reuse_probes cannot be combined with --shuffle_train_labels.")

    output_dir = Path(args.outputs_dir) / "cross_language" / model_tag / "probing"
    run_tag = sanitize_artifact_suffix(args.run_tag)

    def agg_path(stem: str, ext: str) -> Path:
        """Aggregate-output path, suffixed with --run_tag when set so parallel
        runs splitting one job do not overwrite each other's results CSVs."""
        name = f"{stem}.{run_tag}.{ext}" if run_tag else f"{stem}.{ext}"
        return output_dir / name

    results_path = agg_path("results_layerwise", "csv")
    if results_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{results_path} already exists. Pass --overwrite to replace probing outputs."
        )
    for subdir in ("confusion_matrices", "predictions"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    if save_probes:
        (output_dir / "probes").mkdir(parents=True, exist_ok=True)
        (output_dir / "preprocessors").mkdir(parents=True, exist_ok=True)

    train_data, test_data, skipped = load_required_data(
        languages=languages,
        train_languages=train_languages,
        test_languages=test_languages,
        model_tag=model_tag,
        outputs_dir=args.outputs_dir,
        requested_emotions=requested_emotions,
        allow_missing=bool(args.allow_missing),
    )
    n_layers, hidden_dim = infer_activation_shape(train_data, test_data)
    layers = parse_layers(args.layers, n_layers)

    logger.info(
        "Running probing for %s: train=%s test=%s layers=%s norms=%s centers=%s",
        model_tag,
        train_languages,
        test_languages,
        layers,
        feature_norms,
        centers,
    )

    results: list[dict[str, Any]] = []
    per_emotion_rows: list[dict[str, Any]] = []
    n_trained = 0
    n_reused = 0

    for train_lang in train_languages:
        if train_lang not in train_data:
            logger.warning("Skipping train language %s because train data is unavailable.", train_lang)
            continue
        train_split = train_data[train_lang]
        train_labels = list(train_split.labels)
        if args.shuffle_train_labels:
            rng = np.random.default_rng(args.seed)
            train_labels = list(np.asarray(train_labels, dtype=object)[rng.permutation(len(train_labels))])

        for feature_norm in feature_norms:
            for center in centers:
                for layer in layers:
                    # Fit labels once per train condition; each test split is checked for unseen classes.
                    y_train_for_fit = train_labels
                    first_available_test = next(
                        (test_data[lang].labels for lang in test_languages if lang in test_data),
                        train_labels,
                    )
                    y_train, _unused, label_encoder = encode_labels(y_train_for_fit, first_available_test)
                    stem = condition_name(train_lang, layer, feature_norm, center)

                    # Resume mode: reuse a cached probe + preprocessor when one
                    # exists and is compatible; otherwise fall through to train.
                    clf = None
                    preprocessor = None
                    if reuse_probes:
                        cached = load_saved_probe(output_dir, stem)
                        if cached is not None:
                            cached_clf, cached_state, cached_classes, cached_meta = cached
                            if probe_cache_is_compatible(
                                cached_classes, cached_meta, list(label_encoder.classes_), args
                            ):
                                clf, preprocessor = cached_clf, cached_state
                                n_reused += 1
                            else:
                                logger.warning(
                                    "Cached probe %s is incompatible (label set or "
                                    "hyperparameters changed); retraining.",
                                    stem,
                                )

                    if clf is None:
                        X_train_layer = layer_matrix(train_split, layer)
                        X_train_proc, preprocessor = fit_preprocessor(
                            X_train_layer,
                            feature_norm=feature_norm,
                            center=center,
                        )
                        clf = train_linear_probe(
                            X_train_proc,
                            y_train,
                            classifier=args.classifier,
                            C=args.C,
                            seed=args.seed,
                            max_iter=args.max_iter,
                        )
                        n_trained += 1
                        if save_probes:
                            safe_dump_joblib(output_dir / "probes" / f"{stem}.joblib", clf)
                            safe_dump_joblib(
                                output_dir / "preprocessors" / f"{stem}.joblib",
                                {
                                    "feature_norm": feature_norm,
                                    "center": center,
                                    "train_center_mean": preprocessor.train_center_mean,
                                    "scaler": preprocessor.scaler,
                                    "label_classes": list(label_encoder.classes_),
                                    "train_meta": {
                                        "train_language": train_lang,
                                        "layer": layer,
                                        "classifier": args.classifier,
                                        "C": args.C,
                                        "seed": args.seed,
                                        "max_iter": args.max_iter,
                                    },
                                    "note": (
                                        "For center='language_mean', test-time centering subtracts "
                                        "the unlabeled test set global mean."
                                    ),
                                },
                            )

                    for test_lang in test_languages:
                        if test_lang not in test_data:
                            logger.warning(
                                "Skipping %s→%s because valid data is unavailable.",
                                train_lang,
                                test_lang,
                            )
                            continue
                        test_split = test_data[test_lang]
                        y_train_check, y_test, label_encoder = encode_labels(
                            y_train_for_fit,
                            test_split.labels,
                        )
                        if not np.array_equal(y_train, y_train_check):
                            raise RuntimeError("Unexpected train-label encoding drift.")

                        X_test_layer = layer_matrix(test_split, layer)
                        X_test_proc = transform_with_preprocessor(
                            X_test_layer,
                            preprocessor,
                            is_train_language=False,
                        )
                        eval_result = evaluate_probe(clf, X_test_proc, y_test, label_encoder)
                        rel_depth = compute_relative_depth(layer, n_layers)
                        result_row = {
                            "model_tag": model_tag,
                            "family": args.family,
                            "scale": args.scale or "",
                            "variant": args.variant or "",
                            "mode": args.mode,
                            "train_language": train_lang,
                            "test_language": test_lang,
                            "layer": layer,
                            "relative_depth": rel_depth,
                            "feature_norm": feature_norm,
                            "center": center,
                            "classifier": args.classifier,
                            "C": args.C,
                            "seed": args.seed,
                            "accuracy": eval_result["accuracy"],
                            "macro_f1": eval_result["macro_f1"],
                            "weighted_f1": eval_result["weighted_f1"],
                            "balanced_accuracy": eval_result["balanced_accuracy"],
                            "n_train": train_split.n_examples,
                            "n_test": eval_result["n_test"],
                            "n_classes": len(label_encoder.classes_),
                            "train_split": "train",
                            "test_split": "valid",
                        }
                        results.append(result_row)

                        for emotion, metrics in eval_result["per_emotion"].items():
                            per_emotion_rows.append(
                                {
                                    "model_tag": model_tag,
                                    "train_language": train_lang,
                                    "test_language": test_lang,
                                    "layer": layer,
                                    "relative_depth": rel_depth,
                                    "feature_norm": feature_norm,
                                    "center": center,
                                    "emotion": emotion,
                                    "precision": metrics["precision"],
                                    "recall": metrics["recall"],
                                    "f1": metrics["f1"],
                                    "support": metrics["support"],
                                }
                            )

                        pair_stem = pair_condition_name(
                            train_lang, test_lang, layer, feature_norm, center
                        )
                        cm = pd.DataFrame(
                            eval_result["confusion_matrix"],
                            index=label_encoder.classes_,
                            columns=label_encoder.classes_,
                        )
                        safe_write_csv(
                            output_dir / "confusion_matrices" / f"{pair_stem}.csv",
                            cm,
                            index=True,
                            index_label="true_emotion",
                        )
                        write_predictions(
                            output_dir / "predictions" / f"{pair_stem}.csv",
                            test_split.metadata,
                            y_test,
                            eval_result,
                            label_encoder.classes_,
                        )

                    logger.info(
                        "Finished train=%s layer=%d norm=%s center=%s (%d train examples).",
                        train_lang,
                        layer,
                        feature_norm,
                        center,
                        train_split.n_examples,
                    )

    if not results:
        raise ValueError("No probing results were produced.")

    results_df = pd.DataFrame(results)
    best_df = build_best_results(results_df)
    per_emotion_df = pd.DataFrame(per_emotion_rows)
    safe_write_csv(results_path, results_df)
    safe_write_csv(agg_path("results_best_by_train_test", "csv"), best_df)
    safe_write_csv(agg_path("per_emotion_metrics", "csv"), per_emotion_df)

    counts = {
        "train": {lang: data.n_examples for lang, data in sorted(train_data.items())},
        "test": {lang: data.n_examples for lang, data in sorted(test_data.items())},
    }
    run_config = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "args": vars(args),
        "model_tag": model_tag,
        "languages": languages,
        "train_languages": train_languages,
        "test_languages": test_languages,
        "mode": args.mode,
        "feature_norm": feature_norms,
        "center": centers,
        "layers": layers,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "example_counts": counts,
        "skipped": skipped,
        "reuse_probes": reuse_probes,
        "probes_trained": n_trained,
        "probes_reused": n_reused,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    safe_write_json(agg_path("run_config", "json"), run_config)

    logger.info(
        "Probes: trained %d, reused %d (resume mode %s).",
        n_trained, n_reused, "on" if reuse_probes else "off",
    )
    logger.info("Saved layerwise results to %s", results_path)
    logger.info("Saved best-layer summary to %s", agg_path("results_best_by_train_test", "csv"))
    return output_dir


def main(argv: Sequence[str] | None = None) -> None:
    setup_logging()
    args = parse_args(argv)
    run_probe_experiment(args)


if __name__ == "__main__":
    main()
