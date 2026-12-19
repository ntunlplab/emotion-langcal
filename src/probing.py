"""Shared utilities for instance-level emotion probing."""
from __future__ import annotations

import json
import os
import tempfile
from inspect import signature
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler, normalize


REQUIRED_STORY_FIELDS = ("emotion", "topic", "repeat")
SUPPORTED_SPLITS = ("train", "valid")
SUPPORTED_FEATURE_NORMS = ("none", "standardize", "l2", "standardize_l2")
SUPPORTED_CENTERING = ("none", "train_mean", "language_mean")


def load_jsonl(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Load row-based JSONL and validate the minimal story schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    rows: list[dict[str, Any]] = []
    missing_by_line: list[tuple[int, list[str]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row {line_no} in {path} is not an object.")
            missing = [field for field in REQUIRED_STORY_FIELDS if field not in row]
            if missing:
                missing_by_line.append((line_no, missing))
            rows.append(row)

    if missing_by_line:
        examples = "; ".join(
            f"line {line_no}: {missing}" for line_no, missing in missing_by_line[:5]
        )
        missing_union = sorted(
            {field for _line_no, missing in missing_by_line for field in missing}
        )
        raise ValueError(
            f"{path} is missing required story field(s) {missing_union}. "
            f"Expected at least {list(REQUIRED_STORY_FIELDS)}; examples: {examples}"
        )
    if not rows:
        raise ValueError(f"No JSONL rows found in {path}")
    return rows


def load_split_data(
    lang: str,
    model_tag: str,
    split: str,
    outputs_dir: str | os.PathLike = "outputs",
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Load one language/split story table and aligned activations."""
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"split must be one of {SUPPORTED_SPLITS}; got {split!r}")

    root = Path(outputs_dir)
    # Stories are model-agnostic (shared NIM-generated corpus per language);
    # activations remain per-model under their own model_tag dir.
    stories_file = root / lang / "stories" / f"{split}_stories.jsonl"
    activations_file = root / lang / "activations" / model_tag / f"activations.{split}.npy"
    if not stories_file.exists():
        raise FileNotFoundError(f"Missing {split} stories for language {lang}: {stories_file}")
    if not activations_file.exists():
        raise FileNotFoundError(
            f"Missing {split} activations for language {lang}: {activations_file}"
        )

    rows = load_jsonl(stories_file)
    X = np.load(activations_file, mmap_mode="r")
    if X.ndim != 3:
        raise ValueError(
            f"Expected activations with shape (n_examples, n_layers, hidden_dim), "
            f"got {X.shape} from {activations_file}"
        )
    if len(rows) != int(X.shape[0]):
        raise ValueError(
            f"Row count mismatch for {lang}/{model_tag}/{split}: "
            f"{stories_file} has {len(rows)} rows but {activations_file} has {X.shape[0]} rows."
        )

    metadata_rows = []
    labels: list[str] = []
    for row_idx, row in enumerate(rows):
        emotion = str(row["emotion"])
        labels.append(emotion)
        metadata_rows.append(
            {
                "row_idx": row_idx,
                "language": lang,
                "split": split,
                "emotion": emotion,
                "topic": row["topic"],
                "repeat": row["repeat"],
                "text": row.get("text", ""),
            }
        )
    metadata = pd.DataFrame(metadata_rows)
    return X, labels, metadata


def encode_labels(
    train_labels: Iterable[str],
    test_labels: Iterable[str],
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Encode labels with a LabelEncoder fit only on training labels."""
    train_labels = list(train_labels)
    test_labels = list(test_labels)
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_labels)
    known = set(encoder.classes_)
    unseen = sorted({label for label in test_labels if label not in known})
    if unseen:
        raise ValueError(
            f"Test labels contain class(es) unseen in training labels: {unseen}. "
            f"Training classes: {list(encoder.classes_)}"
        )
    y_test = encoder.transform(test_labels)
    return y_train, y_test, encoder


def preprocess_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_norm: str,
    center: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply centering and feature normalization using training-fitted state."""
    if feature_norm not in SUPPORTED_FEATURE_NORMS:
        raise ValueError(
            f"feature_norm must be one of {SUPPORTED_FEATURE_NORMS}; got {feature_norm!r}"
        )
    if center not in SUPPORTED_CENTERING:
        raise ValueError(f"center must be one of {SUPPORTED_CENTERING}; got {center!r}")

    X_train_proc = np.asarray(X_train, dtype=np.float64)
    X_test_proc = np.asarray(X_test, dtype=np.float64)
    info: dict[str, Any] = {
        "feature_norm": feature_norm,
        "center": center,
        "has_scaler_mean": False,
        "has_scaler_scale": False,
        "has_train_center_mean": False,
        "has_test_center_mean": False,
        "scaler": None,
        "train_center_mean": None,
        "test_center_mean": None,
    }

    if center != "none":
        train_mean = X_train_proc.mean(axis=0)
        X_train_proc = X_train_proc - train_mean
        info["train_center_mean"] = train_mean
        info["has_train_center_mean"] = True
        if center == "train_mean":
            X_test_proc = X_test_proc - train_mean
        elif center == "language_mean":
            test_mean = X_test_proc.mean(axis=0)
            X_test_proc = X_test_proc - test_mean
            info["test_center_mean"] = test_mean
            info["has_test_center_mean"] = True

    scaler: StandardScaler | None = None
    if feature_norm in {"standardize", "standardize_l2"}:
        scaler = StandardScaler()
        X_train_proc = scaler.fit_transform(X_train_proc)
        X_test_proc = scaler.transform(X_test_proc)
        info["scaler"] = scaler
        info["has_scaler_mean"] = getattr(scaler, "mean_", None) is not None
        info["has_scaler_scale"] = getattr(scaler, "scale_", None) is not None

    if feature_norm in {"l2", "standardize_l2"}:
        X_train_proc = normalize(X_train_proc, norm="l2", axis=1)
        X_test_proc = normalize(X_test_proc, norm="l2", axis=1)

    return X_train_proc, X_test_proc, info


def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classifier: str = "logistic",
    C: float = 1.0,
    seed: int = 42,
    max_iter: int = 2000,
) -> LogisticRegression:
    """Fit the requested linear probe classifier."""
    if classifier != "logistic":
        raise ValueError("Only classifier='logistic' is currently supported.")
    kwargs = {
        "penalty": "l2",
        "C": C,
        "solver": "lbfgs",
        "max_iter": max_iter,
        "random_state": seed,
        "n_jobs": None,
    }
    # sklearn >= 1.8 removed the multi_class parameter; lbfgs now uses the
    # multinomial objective for multiclass problems by default.
    if "multi_class" in signature(LogisticRegression).parameters:
        kwargs["multi_class"] = "multinomial"
    clf = LogisticRegression(**kwargs)
    return clf.fit(X_train, y_train)


def evaluate_probe(
    clf: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict[str, Any]:
    """Evaluate a fitted probe on encoded labels."""
    y_pred = clf.predict(X_test)
    labels = np.arange(len(label_encoder.classes_))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    per_emotion = {
        str(emotion): {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx, emotion in enumerate(label_encoder.classes_)
    }
    y_prob = clf.predict_proba(X_test) if hasattr(clf, "predict_proba") else None
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(
            f1_score(y_test, y_pred, average="weighted", labels=labels, zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "n_test": int(len(y_test)),
        "y_true": np.asarray(y_test),
        "y_pred": np.asarray(y_pred),
        "y_prob": y_prob,
        "per_emotion": per_emotion,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels),
    }


def compute_relative_depth(layer_idx: int, n_layers: int) -> float:
    if n_layers > 1:
        return float(layer_idx) / float(n_layers - 1)
    return 0.0


def _tmp_path_for(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(fd)
    return Path(tmp_name)


def safe_write_csv(
    path: str | os.PathLike,
    df: pd.DataFrame,
    *,
    index: bool = False,
    index_label: str | None = None,
) -> None:
    """Write a CSV through a same-directory temp file, then atomically replace."""
    path = Path(path)
    tmp = _tmp_path_for(path)
    try:
        df.to_csv(tmp, index=index, index_label=index_label)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def safe_write_json(path: str | os.PathLike, payload: dict[str, Any] | list[Any]) -> None:
    """Write JSON through a same-directory temp file, then atomically replace."""
    path = Path(path)
    tmp = _tmp_path_for(path)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def safe_dump_joblib(path: str | os.PathLike, payload: Any) -> None:
    """Write a joblib artifact through a same-directory temp file."""
    path = Path(path)
    tmp = _tmp_path_for(path)
    try:
        joblib.dump(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
