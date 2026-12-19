from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.activation_extractor import ActivationExtractor, ActivationQualityError


class FakeTokenizer:
    def __call__(
        self,
        texts,
        *,
        return_tensors,
        padding,
        truncation,
        max_length,
    ):
        del return_tensors, padding, truncation
        lengths = [max(1, min(len(text.split()), max_length)) for text in texts]
        seq_len = max(lengths)
        input_ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
        for row_idx, length in enumerate(lengths):
            input_ids[row_idx, -length:] = torch.arange(1, length + 1)
            attention_mask[row_idx, -length:] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class ToyDecoderLayer(torch.nn.Module):
    def __init__(self, hidden_dim: int, mode: str, layer_idx: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.layer_idx = layer_idx

    def forward(self, hidden_states, attention_mask=None):  # noqa: D401
        del attention_mask
        if self.mode == "nan":
            return hidden_states * torch.tensor(float("nan"), device=hidden_states.device)
        if self.mode == "zero":
            return torch.zeros_like(hidden_states)
        return hidden_states + float(self.layer_idx + 1)


class ToyBackbone(torch.nn.Module):
    def __init__(self, n_layers: int, hidden_dim: int, mode: str):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            ToyDecoderLayer(hidden_dim, mode, i) for i in range(n_layers)
        )


class ToyModel(torch.nn.Module):
    def __init__(self, *, n_layers: int = 2, hidden_dim: int = 4, mode: str = "normal"):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_dim)
        self.embed = torch.nn.Embedding(32, hidden_dim)
        self.model = ToyBackbone(n_layers, hidden_dim, mode)
        with torch.no_grad():
            values = torch.arange(32 * hidden_dim, dtype=torch.float32).reshape(32, hidden_dim)
            self.embed.weight.copy_(values + 1.0)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, attention_mask=None, use_cache=False):  # noqa: D401
        del use_cache
        hidden = self.embed(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden, attention_mask=attention_mask)
        return SimpleNamespace(last_hidden_state=hidden)


class ActivationExtractorQualityTests(unittest.TestCase):
    def test_extract_validates_and_returns_pooled_activations(self):
        extractor = ActivationExtractor(max_seq_length=8)
        acts = extractor.extract(
            texts=["one two three", "short"],
            model=ToyModel(),
            tokenizer=FakeTokenizer(),
            n_layers=2,
            batch_size=2,
            skip_first_n_tokens=1,
        )

        self.assertEqual(acts.shape, (2, 2, 4))
        self.assertTrue(np.isfinite(acts).all())
        self.assertTrue((np.linalg.norm(acts, axis=2) > 0).all())

    def test_raises_when_requested_layers_are_missing(self):
        extractor = ActivationExtractor(max_seq_length=8)
        with self.assertRaisesRegex(ActivationQualityError, "only 2 decoder layers"):
            extractor.extract(
                texts=["one two"],
                model=ToyModel(n_layers=2),
                tokenizer=FakeTokenizer(),
                n_layers=3,
                batch_size=1,
            )

    def test_raises_on_nan_pooled_activation(self):
        extractor = ActivationExtractor(max_seq_length=8)
        with self.assertRaisesRegex(ActivationQualityError, "NaN/Inf"):
            extractor.extract(
                texts=["one two"],
                model=ToyModel(mode="nan"),
                tokenizer=FakeTokenizer(),
                n_layers=2,
                batch_size=1,
            )

    def test_raises_on_zero_pooled_activation(self):
        extractor = ActivationExtractor(max_seq_length=8)
        with self.assertRaisesRegex(ActivationQualityError, "zero activation vector"):
            extractor.extract(
                texts=["one two"],
                model=ToyModel(mode="zero"),
                tokenizer=FakeTokenizer(),
                n_layers=2,
                batch_size=1,
            )

    def test_raises_on_empty_texts(self):
        extractor = ActivationExtractor(max_seq_length=8)
        with self.assertRaisesRegex(ValueError, "no texts"):
            extractor.extract(
                texts=[],
                model=ToyModel(),
                tokenizer=FakeTokenizer(),
                n_layers=2,
                batch_size=1,
            )


if __name__ == "__main__":
    unittest.main()
