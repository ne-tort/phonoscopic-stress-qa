from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.verdict import Verdict, expected_margin_verdict, stress_verdict  # noqa: E402


class VerdictTest(unittest.TestCase):
    def test_pass_fail_unknown(self):
        self.assertEqual(expected_margin_verdict(0.8, 0.3), Verdict.PASS)
        self.assertEqual(expected_margin_verdict(-0.8, 0.3), Verdict.FAIL)
        self.assertEqual(expected_margin_verdict(0.2, 0.3), Verdict.UNKNOWN)
        self.assertEqual(expected_margin_verdict(0.0, 0.0), Verdict.UNKNOWN)

    def test_invalid_or_uncalibrated_score_is_unknown(self):
        self.assertEqual(expected_margin_verdict(math.nan, 0.3), Verdict.UNKNOWN)
        self.assertEqual(expected_margin_verdict(math.inf, 0.3), Verdict.UNKNOWN)
        self.assertEqual(expected_margin_verdict(100.0, math.inf), Verdict.UNKNOWN)

    def test_expected_vowel_flips_classification_margin(self):
        self.assertEqual(stress_verdict(0.8, expected_stress_vowel=0, threshold=0.3), Verdict.PASS)
        self.assertEqual(stress_verdict(0.8, expected_stress_vowel=1, threshold=0.3), Verdict.FAIL)
        self.assertEqual(stress_verdict(-0.8, expected_stress_vowel=1, threshold=0.3), Verdict.PASS)

    def test_invalid_expected_vowel_rejected(self):
        with self.assertRaises(ValueError):
            stress_verdict(0.8, expected_stress_vowel=2, threshold=0.3)


if __name__ == "__main__":
    unittest.main()
