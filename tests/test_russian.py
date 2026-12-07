from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.russian import two_stress_hypotheses  # noqa: E402


class RussianHypothesisTest(unittest.TestCase):
    def test_zamok_open_and_reduced_vowels(self):
        first, second = two_stress_hypotheses("замок", ["z̪", "a", "m", "ə", "k"])
        self.assertEqual(first, ["z̪", "a", "m", "ə", "k"])
        self.assertEqual(second, ["z̪", "ɐ", "m", "o", "k"])

    def test_doma_pretonic_and_final_a(self):
        first, second = two_stress_hypotheses("дома", ["d̪", "o", "m", "ə"])
        self.assertEqual(first, ["d̪", "o", "m", "ə"])
        self.assertEqual(second, ["d̪", "ɐ", "m", "a"])

    def test_pili_and_uzhe(self):
        self.assertEqual(
            two_stress_hypotheses("пили", ["pʲ", "i", "ʎ", "ɪ"]),
            (["pʲ", "i", "ʎ", "ɪ"], ["pʲ", "ɪ", "ʎ", "i"]),
        )
        self.assertEqual(
            two_stress_hypotheses("уже", ["u", "ʐ", "ɛ"]),
            (["u", "ʐ", "ɪ"], ["ʊ", "ʐ", "ɛ"]),
        )

    def test_rejects_missing_or_extra_vowels(self):
        with self.assertRaises(ValueError):
            two_stress_hypotheses("замок", ["z̪", "a", "m", "k"])


if __name__ == "__main__":
    unittest.main()
