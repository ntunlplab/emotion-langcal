from __future__ import annotations

import unittest

import torch

from src.steering import EmotionSteerer


class FakeChatTokenizer:
    chat_template = "fake-template"

    def __init__(self, include_attention_mask: bool = True):
        self.include_attention_mask = include_attention_mask
        self.template_calls: list[dict] = []
        self.tokenizer_calls: list[tuple[str, dict]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append({"messages": messages, **kwargs})
        if kwargs["tokenize"]:
            encoded = {"input_ids": torch.tensor([[1, 3, 7]])}
            if self.include_attention_mask:
                encoded["attention_mask"] = torch.tensor([[1, 1, 1]])
            return encoded
        return "<rendered-chat>"

    def __call__(self, text, **kwargs):
        self.tokenizer_calls.append((text, kwargs))
        return {
            "input_ids": torch.tensor([[11, 12]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }


class FakePlainTokenizer(FakeChatTokenizer):
    chat_template = None


class PromptEncodingTests(unittest.TestCase):
    def test_legacy_mode_preserves_render_then_tokenize_path(self):
        tokenizer = FakeChatTokenizer()
        steerer = EmotionSteerer(object(), tokenizer, 27, 40)

        encoded = steerer._encode_prompt("continue")

        self.assertEqual(encoded["input_ids"].tolist(), [[11, 12]])
        self.assertEqual(tokenizer.template_calls[0]["tokenize"], False)
        self.assertEqual(tokenizer.tokenizer_calls[0][0], "<rendered-chat>")
        self.assertEqual(
            tokenizer.tokenizer_calls[0][1],
            {"return_tensors": "pt", "truncation": True, "max_length": 1024},
        )

    def test_native_mode_uses_template_token_ids_without_second_tokenizer_call(self):
        tokenizer = FakeChatTokenizer()
        steerer = EmotionSteerer(
            object(), tokenizer, 27, 40, chat_tokenization="native"
        )

        encoded = steerer._encode_prompt("continue")

        self.assertEqual(encoded["input_ids"].tolist(), [[1, 3, 7]])
        self.assertEqual(tokenizer.tokenizer_calls, [])
        self.assertEqual(
            {key: tokenizer.template_calls[0][key] for key in (
                "tokenize", "add_generation_prompt", "return_tensors",
                "return_dict", "truncation", "max_length",
            )},
            {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_tensors": "pt",
                "return_dict": True,
                "truncation": True,
                "max_length": 1024,
            },
        )

    def test_native_mode_synthesizes_missing_attention_mask(self):
        tokenizer = FakeChatTokenizer(include_attention_mask=False)
        steerer = EmotionSteerer(
            object(), tokenizer, 27, 40, chat_tokenization="native"
        )

        encoded = steerer._encode_prompt("continue")

        self.assertEqual(encoded["attention_mask"].tolist(), [[1, 1, 1]])

    def test_native_mode_rejects_tokenizer_without_chat_template(self):
        steerer = EmotionSteerer(
            object(), FakePlainTokenizer(), 27, 40, chat_tokenization="native"
        )

        with self.assertRaisesRegex(ValueError, "native chat tokenization"):
            steerer._encode_prompt("continue")

    def test_constructor_rejects_unknown_chat_tokenization_mode(self):
        with self.assertRaisesRegex(ValueError, "chat_tokenization"):
            EmotionSteerer(
                object(), FakeChatTokenizer(), 27, 40,
                chat_tokenization="double-tokenize",
            )


if __name__ == "__main__":
    unittest.main()
