from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa.text import clean_text, expected_words, vowel_ordinals  # noqa: E402
from stress_audio_qa.qa.types import QaOptions  # noqa: E402


class CleanTextTests(unittest.TestCase):
    def test_tags_keep_content_brackets_drop_content(self) -> None:
        cleaned, ignored, warnings = clean_text("Привет, <emphasis>мир</emphasis> [смех] {sfx}")
        self.assertEqual(cleaned, "Привет, мир")
        self.assertEqual(ignored, ["<emphasis>", "</emphasis>", "[смех]", "{sfx}"])
        self.assertEqual(warnings, [])

    def test_keep_brackets_option(self) -> None:
        cleaned, ignored, _ = clean_text("раз [два]", strip_brackets=False)
        self.assertEqual(cleaned, "раз два")
        self.assertNotIn("[два]", ignored)

    def test_unclosed_bracket_is_warning(self) -> None:
        _, _, warnings = clean_text("раз [два")
        self.assertIn("unclosed_bracket", warnings)


class ExpectedWordTests(unittest.TestCase):
    def test_yo_is_stressed(self) -> None:
        words = expected_words("ёлка", QaOptions()).words
        self.assertEqual((words[0].stress, words[0].stress_source, words[0].n_vowels), (0, "yo", 2))

    def test_explicit_mark(self) -> None:
        words = expected_words("Приве́т", QaOptions()).words
        self.assertEqual((words[0].text, words[0].stress, words[0].stress_source), ("привет", 1, "corpus"))

    def test_single_vowel_is_single(self) -> None:
        words = expected_words("мир", QaOptions()).words
        self.assertEqual((words[0].stress, words[0].stress_source), (0, "single"))

    def test_unmarked_multivowel_is_not_provided(self) -> None:
        words = expected_words("привет", QaOptions()).words
        self.assertEqual((words[0].stress, words[0].stress_source), (None, "unmarked"))

    def test_ambiguous_marks(self) -> None:
        words = expected_words("при́ве́т", QaOptions()).words
        self.assertEqual((words[0].stress, words[0].stress_source), (None, "ambiguous"))

    def test_dictionary_fills_unmarked(self) -> None:
        class Entry:
            homograph = False
            positions = (1,)

        class Dictionary:
            def lookup(self, letters: str):
                return Entry() if letters == "привет" else None

        words = expected_words("привет", QaOptions(dictionary=Dictionary())).words
        self.assertEqual((words[0].stress, words[0].stress_source), (1, "dictionary"))

    def test_explicit_mark_wins_dictionary_with_warning(self) -> None:
        class Entry:
            homograph = False
            positions = (1,)

        class Dictionary:
            def lookup(self, letters: str):
                return Entry() if letters == "привет" else None

        words = expected_words("при́вет", QaOptions(dictionary=Dictionary())).words
        self.assertEqual((words[0].stress, words[0].stress_source), (0, "corpus"))
        self.assertEqual(words[0].warning, "label_conflict")

    def test_foreign_word_unsupported(self) -> None:
        words = expected_words("hello 123 мир", QaOptions()).words
        self.assertEqual([word.text for word in words], ["hello123", "мир"])
        self.assertTrue(words[0].foreign)
        self.assertFalse(words[1].foreign)

    def test_vowel_ordinals(self) -> None:
        self.assertEqual(vowel_ordinals("привет"), {2: 0, 4: 1})


if __name__ == "__main__":
    unittest.main()
