from __future__ import annotations

import unittest

from src.text_utils import contains_standalone_phrase


class TextUtilsTests(unittest.TestCase):
    def test_contains_standalone_phrase_matches_word_near_punctuation(self):
        self.assertTrue(contains_standalone_phrase("O ni ayọ, nigbamii.", "ayọ"))

    def test_contains_standalone_phrase_ignores_unicode_word_substring(self):
        self.assertFalse(
            contains_standalone_phrase("O ri ijamba ọkọ ayọkẹlẹ kekere.", "ayọ")
        )


if __name__ == "__main__":
    unittest.main()
