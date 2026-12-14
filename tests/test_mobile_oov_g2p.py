"""Тесты rule-based G2P-фолбэка: маппинг в инвентарь учителя и ударение."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.mobile.oov_g2p import g2p_entry  # noqa: E402


class OovG2PTests(unittest.TestCase):
    def test_unknown_stress_keeps_full_vowels(self) -> None:
        # Без метки позиция ударения неизвестна: все гласные полные, признак
        # ударения не выставляется — редукцию разрешает слой замен.
        result = g2p_entry("молоко")
        self.assertIsNotNone(result)
        self.assertEqual(result.phones, ("m", "o", "ɫ", "o", "k", "o"))
        self.assertEqual(result.stress, -1)
        self.assertEqual(result.stressed, -1)

    def test_explicit_stress_reduces_unstressed_vowels(self) -> None:
        result = g2p_entry("кото́м", 1)
        self.assertIsNotNone(result)
        self.assertEqual(result.phones, ("k", "a", "t̪", "o", "m"))
        self.assertEqual(result.stress, 1)
        self.assertEqual(result.stressed, 3)

    def test_yo_carries_stress(self) -> None:
        # «ё» — всегда ударная; без метки односложное слово тоже ударно.
        result = g2p_entry("похлёбка", 0)
        self.assertIsNotNone(result)
        self.assertEqual(result.phones[1], "o")
        self.assertEqual(result.stress, 0)
        self.assertEqual(result.stressed, 1)

    def test_monosyllable_without_mark_is_stressed(self) -> None:
        result = g2p_entry("кот", 0)
        self.assertIsNotNone(result)
        self.assertEqual(result.phones, ("k", "o", "t̪"))
        self.assertEqual((result.stress, result.stressed), (0, 1))

    def test_function_word_devoices_final(self) -> None:
        result = g2p_entry("в")
        self.assertIsNotNone(result)
        self.assertEqual(result.phones, ("f",))

    def test_stress_out_of_range_is_rejected(self) -> None:
        self.assertIsNone(g2p_entry("кот", 5))

    def test_empty_and_non_russian_are_rejected(self) -> None:
        self.assertIsNone(g2p_entry(""))
        self.assertIsNone(g2p_entry("hello"))

    def test_soft_consonants_and_affricates_map_to_teacher_inventory(self) -> None:
        result = g2p_entry("проверяющий", 2)
        self.assertIsNotNone(result)
        # l→ɫ, j→j, щ→ɕː: телефоны должны быть из инвентаря учителя,
        # а не из внутренних токенов G2P.
        self.assertIn("ɕː", result.phones)
        self.assertIn("vʲ", result.phones)
        self.assertNotIn("SH0", result.phones)
        self.assertEqual(result.phones[result.stressed], "a")


if __name__ == "__main__":
    unittest.main()
