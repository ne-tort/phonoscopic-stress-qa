"""Тесты словарей: расширенный (ударные гласные) и буквенный."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import inventory  # noqa: E402

# vocab.json + added_tokens.json базовой модели в порядке id.
BASE_TOKENS = (
    "a b bʲ bʲː bː c cː dzʲː dʐː dʲ dʲː d̪ d̪z̪ d̪ː e f fʲ fʲː i j jː k kː m mʲ mʲː mː n̪ n̪ː o p pʲ pʲː pː "
    "r rʲ rʲː rː spn sʲ sʲː s̪ s̪ː tsʲ tɕ tɕː tʂ tʂː tʲ tʲː t̪ t̪s̪ t̪s̪ː t̪ː u v vʲ vʲː vː x zʲ z̪ z̪ː æ ç ɐ ɕː ə ɛ ɟ ɡ ɣ "
    "ɨ ɪ ɫ ɫː ɲ ɲː ɵ ʂ ʂː ʉ ʊ ʎ ʎː ʐ ʐː ʑː | [UNK] [PAD] <s> </s>"
)


class InventoryTest(unittest.TestCase):
    def test_stress_marks_roundtrip(self):
        self.assertEqual(inventory.stressed("a"), "a\u0301")
        self.assertEqual(inventory.base_form("ɛ\u0301"), "ɛ")
        self.assertEqual(inventory.base_form("s̪ː"), "s̪ː")
        self.assertTrue(inventory.is_stressed("ɨ\u0301"))
        self.assertFalse(inventory.is_stressed("j"))
        self.assertEqual(inventory.ACUTE, "\u0301")

    def test_vowel_sets_match_the_real_inventory(self):
        base = {"a", "ɐ", "e", "ə", "i", "ɪ", "o", "u", "ʊ", "æ", "ɛ", "ɨ", "ɵ", "ʉ"}
        self.assertEqual(inventory.BASE_VOWELS, base)
        self.assertEqual(inventory.FULL_VOWELS, "aeiouæɛɨɵʉ")
        self.assertEqual(set(inventory.REDUCED_VOWELS), {"ɐ", "ə", "ɪ", "ʊ"})
        self.assertFalse(set(inventory.FULL_VOWELS) & set(inventory.REDUCED_VOWELS))
        self.assertEqual(inventory.STRESSABLE_LETTERS, "аеиоуыэюя")
        self.assertEqual(len(inventory.RUSSIAN_LETTERS), 33)
        self.assertNotIn("ё", inventory.STRESSABLE_LETTERS)

    def test_extend_vocab_keeps_base_ids_and_appends_stressed(self):
        # Реальный словарь Phonoscopic: 93 → 107, id базы и v2 (до 103) без изменений.
        tokens = BASE_TOKENS.split()
        self.assertEqual(len(tokens), 93)
        base = dict(enumerate(tokens))
        extended = inventory.extend_vocab(base)
        self.assertEqual(len(extended), inventory.extended_size(93))
        self.assertEqual(len(extended), 107)
        self.assertEqual({index: extended[index] for index in base}, base)
        self.assertEqual([extended[index] for index in range(93, 103)], [vowel + "\u0301" for vowel in "aeiouæɛɨɵʉ"])
        self.assertEqual([extended[index] for index in range(103, 107)], [vowel + "\u0301" for vowel in "ɐəɪʊ"])
        ids = inventory.token_ids(extended)
        self.assertEqual(inventory.stressed_id("a", ids), 93)  # a → á
        self.assertEqual(inventory.stressed_id("ɛ", ids), 99)  # ɛ → ɛ́
        self.assertEqual(inventory.stressed_id("ʉ", ids), 102)  # ʉ → ʉ́
        self.assertEqual(inventory.stressed_id("ɐ", ids), 103)  # ɐ → ɐ́
        self.assertEqual(inventory.stressed_id("ʊ", ids), 106)  # ʊ → ʊ́
        self.assertIsNone(inventory.stressed_id("j", ids))  # согласный
        # Урезанный словарь тоже расширяется — только по присутствующим гласным.
        small = inventory.extend_vocab({0: "a", 1: "b", 2: "[PAD]", 3: "æ", 4: "ɛ"})
        self.assertEqual(small, {0: "a", 1: "b", 2: "[PAD]", 3: "æ", 4: "ɛ", 5: "a\u0301", 6: "æ\u0301", 7: "ɛ\u0301"})
        self.assertEqual(inventory.extended_size(5, small), 8)
        tiny = inventory.extend_vocab({0: "a", 1: "ɐ", 2: "[PAD]"})
        self.assertEqual(tiny, {0: "a", 1: "ɐ", 2: "[PAD]", 3: "a\u0301", 4: "ɐ\u0301"})
        with self.assertRaises(ValueError):
            inventory.extend_vocab({0: "a", 2: "e"})  # id не образуют 0..N-1
        with self.assertRaises(ValueError):
            inventory.token_ids({0: "a", 1: "a"})  # повтор токена

    def test_letter_vocab_has_44_tokens_with_blank_last(self):
        letters = inventory.letter_vocab()
        self.assertEqual(len(letters), 44)
        self.assertEqual(letters[43], "[PAD]")
        self.assertEqual(letters[42], "|")
        self.assertEqual(letters[33], "а\u0301")
        self.assertEqual(letters[41], "я\u0301")
        tokens = list(letters.values())
        self.assertIn("ё", tokens)
        self.assertNotIn("ё\u0301", tokens)
        self.assertEqual(len(set(tokens)), 44)
        self.assertEqual(inventory.letter_blank_id(), 43)

    def test_canonical_table_keeps_full_vowels_sorted_by_count(self):
        raw = {"а": {"a": 90, "ɐ": 40, "æ": 10}, "е": {"e": 30, "ɛ": 70, "ɪ": 5}}
        table = inventory.canonical_table(raw)
        self.assertEqual(table, {"а": ["a", "æ"], "е": ["ɛ", "e"]})
        self.assertEqual(inventory.canonical_table({}), {})
        with self.assertRaises(ValueError):
            inventory.canonical_table({"а": {"a": 10}, "б": {"a": 1}})  # согласная буква
        with self.assertRaises(ValueError):
            inventory.canonical_table({"а": {"ɐ": 10}})  # ни одной полной гласной

    def test_canonical_table_share_threshold(self):
        # «æ» у «я» реже 5% — ошибка базовой модели, а не допустимый аллофон.
        self.assertEqual(inventory.canonical_table({"я": {"a": 90, "ɐ": 8, "æ": 1}}), {"я": ["a"]})
        self.assertEqual(inventory.canonical_table({"я": {"a": 90, "ɐ": 5, "æ": 5}}), {"я": ["a", "æ"]})

    def test_load_canonical_requires_all_letters(self):
        import json
        import tempfile

        raw = {"а": "a", "е": "e", "и": "i", "о": "o", "у": "u", "ы": "ɨ", "э": "ɛ", "ю": "u", "я": "a", "ё": "o"}
        canonical = {letter: {token: 100} for letter, token in raw.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            self.assertEqual(inventory.load_canonical(path), inventory.DEFAULT_CANONICAL)  # отчёта нет — ожидаемая
            path.write_text(json.dumps({"canonical": canonical}, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(inventory.load_canonical(path), {letter: [token] for letter, token in raw.items()})
            del canonical["ё"]
            path.write_text(json.dumps({"canonical": canonical}, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ё"):
                inventory.load_canonical(path)


if __name__ == "__main__":
    unittest.main()
