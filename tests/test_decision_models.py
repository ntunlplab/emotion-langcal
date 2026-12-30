"""Checks for scripts/decision_models (no model, no GPU)."""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DM = os.path.join(ROOT, "scripts", "decision_models")
sys.path.insert(0, DM)

import glide_validate as G  # noqa: E402


def _write_tree(root, langs, per_emotion=4):
    for lang in langs:
        d = os.path.join(root, lang, "stories")
        os.makedirs(d)
        with open(os.path.join(d, "stories.jsonl"), "w", encoding="utf-8") as f:
            for e in G.EMOTIONS20 + ["neutral"]:
                for i in range(per_emotion):
                    f.write(json.dumps({"id": f"{e}_{i}", "emotion": e, "topic": "t", "repeat": i,
                                        "text": f"{lang} {e} {i}"}) + "\n")


def _prepare(outputs_dir, langs, out):
    subprocess.run([sys.executable, os.path.join(DM, "glide_validate.py"), "prepare-stories",
                    "--langs", langs, "--per_cell", "2", "--outputs_dir", outputs_dir, "--out", out],
                   check=True, capture_output=True)
    with open(out, encoding="utf-8") as f:
        return {json.loads(l)["id"] for l in f if l.strip()}


class TestAuroc(unittest.TestCase):
    def test_matches_pairwise_definition_with_ties(self):
        rng = random.Random(1)
        pos = [rng.choice([0.1, 0.2, 0.5, 0.9]) for _ in range(30)]
        neg = [rng.choice([0.1, 0.2, 0.5]) for _ in range(40)]
        ref = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
        self.assertAlmostEqual(G.auroc(pos, neg), ref)

    def test_empty_class_is_nan(self):
        self.assertNotEqual(G.auroc([], [0.1]), G.auroc([], [0.1]))


class TestPrepareStories(unittest.TestCase):
    """The sample is drawn with one RNG shared across languages, so the paper's sample
    is reproduced only with the language order given in the README."""

    def test_deterministic_and_order_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_tree(tmp, ["en", "zh", "sw"])
            a = _prepare(tmp, "en,zh,sw", os.path.join(tmp, "a.jsonl"))
            b = _prepare(tmp, "en,zh,sw", os.path.join(tmp, "b.jsonl"))
            c = _prepare(tmp, "sw,zh,en", os.path.join(tmp, "c.jsonl"))
            self.assertEqual(a, b)
            self.assertEqual(len(a), 3 * 21 * 2)
            self.assertNotEqual(a, c)


class TestFullCorpusAuroc(unittest.TestCase):
    def test_range_of_empty_group(self):
        import full_corpus_auroc as F
        self.assertEqual(F.fmt_range([]), "—")
        self.assertEqual(F.fmt_range([float("nan"), 0.91, 0.95]), "0.91–0.95")


if __name__ == "__main__":
    unittest.main()
