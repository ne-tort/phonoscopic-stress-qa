"""Тесты текста: очистка разметки, ударение и override-позиции."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.mobile.assessment import ExpectedPhone, ExpectedWord  # noqa: E402
from stress_audio_qa.mobile.lexicon import Entry, PronunciationLexicon  # noqa: E402
from stress_audio_qa.pronunciation.text import (  # noqa: E402
    apply_stress_overrides,
    clean_text,
    stressed_words,
    vowel_ordinal,
)

ACUTE = "\u0301"


def lexicon(*entries: Entry) -> PronunciationLexicon:
    return PronunciationLexicon(entries)


def entry(word: str, stress: int, phones: tuple[str, ...]) -> Entry:
    return Entry(word=word, stress=stress, phones=phones, stressed=-1, count=1)


def phone(token: str, word: int, *, stress: int = -1, final: bool = False) -> ExpectedPhone:
    return ExpectedPhone(token=token, token_id={"b": 0, "a": 1}[token], word=word, stress=stress, word_final=final, next_token=None)


class CleanTextTests(unittest.TestCase):
    def test_tags_brackets_braces(self) -> None:
        cleaned, ignored, warnings = clean_text("Он <emphasis>очень</emphasis> [angry] важен {sfx-1}.")
        self.assertIn("очень", cleaned)
        self.assertNotIn("emphasis", cleaned)
        self.assertNotIn("angry", cleaned)
        self.assertNotIn("sfx", cleaned)
        self.assertEqual(ignored, ["<emphasis>", "</emphasis>", "[angry]", "{sfx-1}"])
        self.assertEqual(warnings, [])

    def test_brackets_can_be_speech(self) -> None:
        cleaned, ignored, _ = clean_text("[да] конечно {sfx}", strip_brackets=False)
        self.assertIn("да", cleaned)
        self.assertNotIn("[", cleaned)
        self.assertNotIn("{", cleaned)
        self.assertEqual(ignored, ["{sfx}"])

    def test_unclosed_markup_warns(self) -> None:
        _, _, warnings = clean_text("текст [ремарка")
        self.assertEqual(warnings, ["unclosed_markup"])

    def test_whitespace_collapsed(self) -> None:
        cleaned, _, _ = clean_text("  а   <b> б </b>\n в  ")
        self.assertEqual(cleaned, "а б в")


class StressedTextTests(unittest.TestCase):
    def test_acute_from_text(self) -> None:
        words, per_word, display, unmarked = stressed_words("ба́ба", lexicon(entry("баба", 0, ("b", "a", "b", "a"))))
        self.assertEqual(len(words), 1)
        self.assertEqual(per_word[0], "ба́ба")
        self.assertEqual(display, "ба́ба")
        self.assertEqual(unmarked, [])

    def test_plus_notation(self) -> None:
        _, per_word, _, _ = stressed_words("б+аба", lexicon(entry("баба", 0, ("b", "a", "b", "a"))))
        self.assertEqual(per_word[0], "ба́ба")

    def test_yo_is_stressed_without_extra_mark(self) -> None:
        _, per_word, _, _ = stressed_words("ёлка", lexicon(entry("елка", 0, ("j", "o", "l", "k", "a"))))
        self.assertEqual(per_word[0], "ёлка")

    def test_unambiguous_lexicon_stress(self) -> None:
        _, per_word, _, _ = stressed_words("снова", lexicon(entry("снова", 0, ("s", "n", "o", "v", "a"))))
        self.assertEqual(per_word[0], "сно́ва")

    def test_ambiguous_word_stays_unmarked(self) -> None:
        words = lexicon(
            entry("снова", 0, ("s", "n", "o", "v", "a")),
            entry("снова", 1, ("s", "n", "o", "v", "a")),
        )
        _, per_word, display, unmarked = stressed_words("снова", words)
        self.assertIsNone(per_word[0])
        self.assertEqual(display, "снова")
        self.assertEqual(unmarked, [0])

    def test_foreign_word_is_not_stressed(self) -> None:
        _, per_word, _, unmarked = stressed_words("hello", lexicon())
        self.assertIsNone(per_word[0])
        self.assertEqual(unmarked, [0])

    def test_override_wins_over_text(self) -> None:
        _, per_word, _, _ = stressed_words("ба́ба", lexicon(entry("баба", 0, ("b", "a", "b", "a"))), stress=[1])
        self.assertEqual(per_word[0], "баба́")

    def test_override_length_must_match(self) -> None:
        with self.assertRaises(ValueError):
            stressed_words("баба", lexicon(entry("баба", 0, ("b", "a", "b", "a"))), stress=[0, 1])

    def test_override_out_of_vowels(self) -> None:
        with self.assertRaises(ValueError):
            stressed_words("баба", lexicon(entry("баба", 0, ("b", "a", "b", "a"))), stress=[2])

    def test_override_rejects_bool(self) -> None:
        with self.assertRaises(ValueError):
            stressed_words("баба", lexicon(entry("баба", 0, ("b", "a", "b", "a"))), stress=[True])


class ApplyStressTests(unittest.TestCase):
    def setUp(self) -> None:
        self.phones = [
            phone("b", 0),
            phone("a", 0, stress=0),
            phone("b", 0),
            phone("a", 0, stress=1, final=True),
        ]
        self.words = [ExpectedWord("баба", 0, 4)]

    def test_override_moves_stress(self) -> None:
        phones, applied = apply_stress_overrides(self.phones, self.words, [0])
        self.assertEqual(applied, 1)
        self.assertEqual([item.stress for item in phones], [-1, 1, -1, 0])

    def test_none_keeps_text_stress(self) -> None:
        phones, applied = apply_stress_overrides(self.phones, self.words, [None])
        self.assertEqual(applied, 0)
        self.assertEqual([item.stress for item in phones], [-1, 0, -1, 1])

    def test_oov_word_cannot_be_stressed(self) -> None:
        words = [ExpectedWord("неизвестно", 0, 0)]
        with self.assertRaises(ValueError):
            apply_stress_overrides([], words, [0])

    def test_vowel_ordinal(self) -> None:
        self.assertEqual(vowel_ordinal(self.phones, self.words[0], 3), 1)
        self.assertEqual(vowel_ordinal(self.phones, self.words[0], 1), 0)
        self.assertIsNone(vowel_ordinal(self.phones, self.words[0], 0))
        self.assertIsNone(vowel_ordinal(self.phones, self.words[0], 9))


if __name__ == "__main__":
    unittest.main()
