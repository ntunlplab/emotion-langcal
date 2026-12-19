from __future__ import annotations

import unittest

import torch

from src.model_loader import ModelLoader, resolve_model_dtype


class ModelDtypeTests(unittest.TestCase):
    def test_resolves_supported_dtype_names(self):
        self.assertIs(resolve_model_dtype("bfloat16"), torch.bfloat16)
        self.assertIs(resolve_model_dtype("float16"), torch.float16)

    def test_rejects_unsupported_dtype_name(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model dtype"):
            resolve_model_dtype("float32")

    def test_model_loader_default_remains_bfloat16(self):
        loader = ModelLoader("unused-model-path")

        self.assertIs(loader.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
