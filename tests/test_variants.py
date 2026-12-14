"""Тесты допустимых замен: редукция, оглушение, палатализация и границы ошибок."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import inventory  # noqa: E402
from stress_audio_qa.mobile.variants import ERROR, NEAR, OK, compare, token_class  # noqa: E402


class VariantTests(unittest.TestCase):
    def test_same_token(self) -> None:
        self.assertEqual(compare("a", "a").status, OK)

    def test_stressed_vowel_cannot_reduce(self) -> None:
        result = compare("a", "ɐ", expected_stress=1)
        self.assertEqual(result.status, ERROR)
        self.assertEqual(result.reason, "stressed_reduced")

    def test_unstressed_vowel_reduces(self) -> None:
        self.assertEqual(compare("a", "ɐ", expected_stress=0).status, OK)
        self.assertEqual(compare("o", "ə", expected_stress=0).status, OK)
        self.assertEqual(compare("e", "ɪ", expected_stress=0).status, OK)
        self.assertEqual(compare("u", "ʊ", expected_stress=0).status, OK)

    def test_wrong_reduction(self) -> None:
        self.assertEqual(compare("u", "ɪ", expected_stress=0).status, ERROR)

    def test_full_allophones(self) -> None:
        self.assertEqual(compare("a", "æ").status, OK)
        self.assertEqual(compare("e", "ɛ").status, OK)
        self.assertEqual(compare("a", "i").status, ERROR)

    def test_overarticulation(self) -> None:
        self.assertEqual(compare("ɐ", "a", expected_stress=0).status, OK)
        self.assertEqual(compare("ɐ", "a", expected_stress=1).status, NEAR)

    def test_final_devoicing(self) -> None:
        result = compare("b", "p", word_final=True)
        self.assertEqual(result.status, OK)
        self.assertEqual(result.reason, "final_devoicing")

    def test_voicing_assimilation(self) -> None:
        result = compare("b", "p", next_token="t")
        self.assertEqual(result.status, OK)
        self.assertEqual(result.reason, "voicing_assimilation")

    def test_voicing_before_vowel_is_near(self) -> None:
        result = compare("b", "p", next_token="a")
        self.assertEqual(result.status, NEAR)

    def test_family_and_palatalization(self) -> None:
        self.assertEqual(compare("b", "bʲ").status, NEAR)
        self.assertEqual(compare("b", "d").status, ERROR)

    def test_special_tokens(self) -> None:
        self.assertEqual(compare(inventory.WORD_BOUNDARY, inventory.WORD_BOUNDARY).status, OK)
        self.assertEqual(compare(inventory.WORD_BOUNDARY, inventory.UNK).status, ERROR)

    def test_token_class_strips_stress(self) -> None:
        self.assertEqual(token_class(inventory.stressed("a")), "vowel_full")
        self.assertEqual(token_class(inventory.stressed("ɐ")), "vowel_reduced")
        self.assertEqual(token_class("bʲ"), "consonant")


if __name__ == "__main__":
    unittest.main()
