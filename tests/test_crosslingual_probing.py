from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.probing import (
    evaluate_probe,
    load_split_data,
    preprocess_features,
    train_linear_probe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def load_script_module(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


PROBE_SCRIPT = load_script_module("10_probe_emotion_crosslingual.py", "probe_crosslingual_module")


class CrosslingualProbingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.outputs_dir = Path(self.tmp.name) / "outputs"
        self.model_tag = "FakeModel"
        self.emotions = ["happy", "sad", "angry"]
        self._write_fake_outputs(self.outputs_dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _rows_for(self, lang: str, split: str) -> list[dict[str, object]]:
        rows = []
        for emotion in self.emotions:
            for repeat in range(3):
                topic = f"{lang}_{split}_topic_{repeat}"
                rows.append(
                    {
                        "id": f"{emotion}_{topic}_{repeat:04d}",
                        "emotion": emotion,
                        "topic": topic,
                        "repeat": repeat,
                        "text": f"{lang} {split} {emotion} story {repeat}",
                        "split": split,
                    }
                )
        return rows

    def _activations_for(self, rows: list[dict[str, object]], lang: str, split: str) -> np.ndarray:
        bases = {
            "happy": np.asarray([4.0, 0.0, 0.0, 0.0]),
            "sad": np.asarray([0.0, 4.0, 0.0, 0.0]),
            "angry": np.asarray([0.0, 0.0, 4.0, 0.0]),
        }
        lang_shift = {"en": 0.0, "zh": 0.4}[lang]
        split_shift = {"train": 0.0, "valid": 0.1}[split]
        acts = np.zeros((len(rows), 2, 4), dtype=np.float32)
        for idx, row in enumerate(rows):
            emotion = str(row["emotion"])
            repeat = int(row["repeat"])
            noise = np.asarray([0.01 * repeat, 0.02 * repeat, 0.03 * repeat, 0.04 * repeat])
            acts[idx, 0, :] = bases[emotion] + lang_shift + split_shift + noise
            acts[idx, 1, :] = bases[emotion][::-1] + 0.5 * lang_shift + split_shift + noise
        return acts

    def _write_jsonl(self, path: Path, rows: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _write_fake_outputs(self, outputs_dir: Path) -> None:
        for lang in ("en", "zh"):
            story_dir = outputs_dir / lang / "stories"
            act_dir = outputs_dir / lang / "activations" / self.model_tag
            act_dir.mkdir(parents=True, exist_ok=True)
            for split in ("train", "valid"):
                rows = self._rows_for(lang, split)
                self._write_jsonl(story_dir / f"{split}_stories.jsonl", rows)
                np.save(act_dir / f"activations.{split}.npy", self._activations_for(rows, lang, split))

    def _probe_args(self, mode: str, extra: list[str] | None = None) -> list[str]:
        args = [
            "--model_tag_override",
            self.model_tag,
            "--outputs_dir",
            str(self.outputs_dir),
            "--languages",
            "en,zh",
            "--mode",
            mode,
            "--layers",
            "0",
            "--feature_norm",
            "standardize",
            "--center",
            "none",
            "--emotions",
            "happy,sad,angry",
            "--max_iter",
            "200",
            "--overwrite",
        ]
        if extra:
            args.extend(extra)
        return args

    def test_load_split_data_row_count_matches_activation_count(self):
        X, labels, metadata = load_split_data(
            "en",
            self.model_tag,
            "train",
            outputs_dir=self.outputs_dir,
        )
        self.assertEqual(X.shape, (9, 2, 4))
        self.assertEqual(len(labels), 9)
        self.assertEqual(len(metadata), 9)
        self.assertIn("text", metadata.columns)

    def test_load_split_data_raises_on_row_activation_mismatch(self):
        act_path = self.outputs_dir / "en" / "activations" / self.model_tag / "activations.valid.npy"
        np.save(act_path, np.zeros((8, 2, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            load_split_data("en", self.model_tag, "valid", outputs_dir=self.outputs_dir)

    def test_preprocess_features_standardize_fits_train(self):
        X_train = np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        X_test = np.asarray([[10.0, 20.0], [30.0, 40.0]])
        X_train_p, X_test_p, info = preprocess_features(
            X_train,
            X_test,
            feature_norm="standardize",
            center="none",
        )
        self.assertEqual(X_train_p.shape, X_train.shape)
        self.assertEqual(X_test_p.shape, X_test.shape)
        np.testing.assert_allclose(X_train_p.mean(axis=0), np.zeros(2), atol=1e-7)
        self.assertTrue(info["has_scaler_mean"])
        self.assertTrue(info["has_scaler_scale"])

    def test_train_linear_probe_and_evaluate_probe(self):
        X_train = np.asarray(
            [
                [3.0, 0.0],
                [2.8, 0.1],
                [0.0, 3.0],
                [0.2, 2.9],
                [-3.0, 0.0],
                [-2.8, 0.1],
            ]
        )
        y_train = np.asarray([0, 0, 1, 1, 2, 2])
        clf = train_linear_probe(X_train, y_train, max_iter=200)
        result = evaluate_probe(clf, X_train, y_train, _FakeEncoder(["happy", "sad", "angry"]))
        self.assertIn("accuracy", result)
        self.assertIn("macro_f1", result)
        self.assertEqual(result["confusion_matrix"].shape, (3, 3))

    def test_mode_mvp_only_runs_english_train_pairs(self):
        args = PROBE_SCRIPT.parse_args(self._probe_args("mvp"))
        out_dir = PROBE_SCRIPT.run_probe_experiment(args)
        df = pd.read_csv(out_dir / "results_layerwise.csv")
        pairs = set(zip(df["train_language"], df["test_language"]))
        self.assertEqual(pairs, {("en", "en"), ("en", "zh")})

    def test_mode_full_runs_all_language_pairs(self):
        args = PROBE_SCRIPT.parse_args(self._probe_args("full"))
        out_dir = PROBE_SCRIPT.run_probe_experiment(args)
        df = pd.read_csv(out_dir / "results_layerwise.csv")
        pairs = set(zip(df["train_language"], df["test_language"]))
        self.assertEqual(pairs, {("en", "en"), ("en", "zh"), ("zh", "en"), ("zh", "zh")})

    def test_results_layerwise_contains_required_columns(self):
        args = PROBE_SCRIPT.parse_args(self._probe_args("mvp"))
        out_dir = PROBE_SCRIPT.run_probe_experiment(args)
        df = pd.read_csv(out_dir / "results_layerwise.csv")
        required = {
            "model_tag",
            "family",
            "scale",
            "variant",
            "mode",
            "train_language",
            "test_language",
            "layer",
            "relative_depth",
            "feature_norm",
            "center",
            "classifier",
            "C",
            "seed",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "balanced_accuracy",
            "n_train",
            "n_test",
            "n_classes",
            "train_split",
            "test_split",
        }
        self.assertTrue(required.issubset(df.columns))

    def test_predictions_csv_contains_margin(self):
        args = PROBE_SCRIPT.parse_args(self._probe_args("mvp"))
        out_dir = PROBE_SCRIPT.run_probe_experiment(args)
        pred_path = (
            out_dir
            / "predictions"
            / "train-en_test-zh_layer-0_norm-standardize_center-none.csv"
        )
        df = pd.read_csv(pred_path)
        self.assertIn("margin", df.columns)

    def test_confusion_matrix_labels_are_emotions(self):
        args = PROBE_SCRIPT.parse_args(self._probe_args("mvp"))
        out_dir = PROBE_SCRIPT.run_probe_experiment(args)
        cm_path = (
            out_dir
            / "confusion_matrices"
            / "train-en_test-zh_layer-0_norm-standardize_center-none.csv"
        )
        cm = pd.read_csv(cm_path, index_col=0)
        self.assertEqual(set(cm.index), set(self.emotions))
        self.assertEqual(set(cm.columns), set(self.emotions))


class _FakeEncoder:
    def __init__(self, classes: list[str]):
        self.classes_ = np.asarray(classes)


if __name__ == "__main__":
    unittest.main()
