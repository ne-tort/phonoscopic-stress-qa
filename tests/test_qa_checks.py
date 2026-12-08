from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa.checks import check_consonants, check_stress, check_vowels  # noqa: E402
from stress_audio_qa.qa.types import ExpectedWord, FreeLetter, FreeWord, PhoneSegment, TimedLetter, VowelReport  # noqa: E402
from stress_audio_qa.verdict import Verdict  # noqa: E402

WORD = ExpectedWord(0, "привет", 2, 1, "corpus")
WORD3 = ExpectedWord(0, "дорога", 3, 1, "corpus")


def letter(char: str, frame: int, stress: bool = False) -> TimedLetter:
    return TimedLetter(char, char, frame, frame + 1, frame * 20.0, (frame + 1) * 20.0, 0.0, 0.0, None)


def phone(token: str, frame: int, stressed: bool = False, margin: float = 0.0) -> PhoneSegment:
    return PhoneSegment(
        token=token, base=token, stressed=stressed, start_frame=frame, end_frame=frame + 1,
        first_lp=0.0, margin=margin, acute=None,
        segment_start_ms=frame * 20.0, segment_end_ms=(frame + 1) * 20.0, peak_ms=(frame + 0.5) * 20.0,
    )


def letters() -> list[TimedLetter]:
    return [letter(char, index) for index, char in enumerate(WORD.text)]


def free_word(stress: int | None, word: ExpectedWord = WORD, margins: dict[int, float] | None = None) -> FreeWord:
    vowel_positions = [index for index, char in enumerate(word.text) if char in "аеёиоуыэюя"]
    stressed_position = None if stress is None else vowel_positions[stress]
    items = tuple(
        FreeLetter(char, char, index, index + 1, 0.0, 0.0 if margins is None else margins.get(index, 0.0), None, index == stressed_position)
        for index, char in enumerate(word.text)
    )
    return FreeWord(word.text, items, 0, len(items))


def vowel_report(
    phone_token: str | None,
    stressed: bool,
    margin: float | None,
    *,
    letter: str = "и",
    letter_margin: float | None = 0.0,
    letter_stressed: bool = False,
) -> VowelReport:
    return VowelReport(
        letter=letter, start_ms=0.0, end_ms=20.0, phone=phone_token,
        phone_start_ms=0.0 if phone_token is not None else None,
        phone_end_ms=20.0 if phone_token is not None else None,
        phone_margin=margin, phone_acute=None,
        phone_first_lp=0.0 if phone_token is not None else None,
        phone_stressed=stressed if phone_token is not None else None,
        letter_margin=letter_margin, letter_acute=None,
        letter_first_lp=0.0, letter_stressed=letter_stressed, expected_stress=1, verdict=Verdict.PASS,
    )


class VowelTests(unittest.TestCase):
    def test_paired_vowels_pass(self) -> None:
        phones = [phone("i", 2), phone("e", 4)]
        reports, verdict, warnings = check_vowels(WORD, letters(), phones, True, free_word(1))
        self.assertEqual(verdict, Verdict.PASS)
        self.assertEqual([report.phone for report in reports], ["i", "e"])
        self.assertEqual(warnings, [])

    def test_no_vowel_phone_fails(self) -> None:
        phones = [phone("p", 0), phone("r", 1), phone("v", 3)]
        reports, verdict, _ = check_vowels(WORD, letters(), phones, True, free_word(1))
        self.assertEqual(verdict, Verdict.FAIL)
        self.assertTrue(any(report.verdict is Verdict.FAIL for report in reports))

    def test_stressed_vowel_without_pair_fails(self) -> None:
        phones = [phone("i", 2)]
        _, verdict, _ = check_vowels(WORD, letters(), phones, True, free_word(1))
        self.assertEqual(verdict, Verdict.FAIL)

    def test_extra_vowel_phone_is_warning(self) -> None:
        phones = [phone("i", 2), phone("e", 4), phone("a", 5)]
        _, verdict, warnings = check_vowels(WORD, letters(), phones, True, free_word(1))
        self.assertEqual(verdict, Verdict.PASS)
        self.assertIn("extra_vowel_phone", warnings)

    def test_non_exact_word_unknown(self) -> None:
        _, verdict, _ = check_vowels(WORD, letters(), [phone("i", 2)], False, None)
        self.assertEqual(verdict, Verdict.UNKNOWN)


class ConsonantTests(unittest.TestCase):
    def test_consonants_are_soft(self) -> None:
        reports, verdict = check_consonants(WORD, letters(), [phone("p", 0), phone("r", 1), phone("v", 3), phone("t", 5)], True)
        self.assertEqual(verdict, Verdict.PASS)
        self.assertEqual(len(reports), 4)


class StressTests(unittest.TestCase):
    def test_both_heads_agree_with_expected(self) -> None:
        reports = [vowel_report("i", False, 0.0), vowel_report("e", True, 10.0)]
        result = check_stress(WORD, True, free_word(1), reports)
        self.assertEqual((result.phone, result.letter, result.verdict, result.status), (1, 1, Verdict.PASS, "pass"))

    def test_both_heads_agree_on_other_stress_fails(self) -> None:
        word = ExpectedWord(0, "привет", 2, 0, "corpus")
        reports = [vowel_report("i", False, 0.0), vowel_report("e", True, 10.0)]
        result = check_stress(word, True, free_word(1), reports)
        self.assertEqual(result.verdict, Verdict.FAIL)
        self.assertEqual(result.status, "fail")

    def test_heads_disagree_unknown(self) -> None:
        reports = [vowel_report("i", False, 10.0), vowel_report("e", True, 0.0)]
        result = check_stress(WORD, True, free_word(1), reports)
        self.assertEqual(result.verdict, Verdict.UNKNOWN)
        self.assertEqual(result.status, "unknown")

    def test_single_vowel_not_applicable(self) -> None:
        word = ExpectedWord(0, "мир", 1, 0, "single")
        result = check_stress(word, True, None, [])
        self.assertEqual(result.status, "not_applicable")

    def test_without_expected_stress_not_provided(self) -> None:
        word = ExpectedWord(0, "привет", 2, None, "unmarked")
        result = check_stress(word, True, free_word(None), [])
        self.assertEqual(result.status, "not_provided")

    def test_non_exact_word_skipped(self) -> None:
        result = check_stress(WORD, False, None, [])
        self.assertEqual(result.status, "skipped_word")

    def test_exact_word_without_free_letters_skipped(self) -> None:
        reports = [vowel_report("i", False, 0.0), vowel_report("e", True, 10.0)]
        result = check_stress(WORD, True, None, reports)
        self.assertEqual(result.status, "skipped_vowel")
        self.assertEqual(result.verdict, Verdict.UNKNOWN)

    def test_basis_is_not_calibrated(self) -> None:
        reports = [vowel_report("i", False, 0.0), vowel_report("e", True, 10.0)]
        result = check_stress(WORD, True, free_word(1), reports)
        self.assertEqual(result.basis, "both_heads_agree")
        self.assertFalse(result.calibrated)

    def test_partial_missing_unstressed_vowel_passes(self) -> None:
        reports = [
            vowel_report("a", False, 1.0, letter="о", letter_margin=1.0),
            vowel_report("o", True, 10.0, letter="о", letter_margin=10.0),
            vowel_report(None, False, None, letter="а", letter_margin=0.0),
        ]
        result = check_stress(WORD3, True, free_word(1, WORD3, {1: 1.0, 3: 10.0, 5: 0.0}), reports)
        self.assertEqual((result.phone, result.letter, result.verdict, result.status), (1, 1, Verdict.PASS, "pass"))
        self.assertEqual(result.basis, "both_heads_agree_partial")

    def test_partial_heads_agree_on_other_stress_unknown(self) -> None:
        reports = [
            vowel_report("a", True, 10.0, letter="о", letter_margin=10.0),
            vowel_report("o", False, 1.0, letter="о", letter_margin=1.0),
            vowel_report(None, False, None, letter="а", letter_margin=0.0),
        ]
        result = check_stress(WORD3, True, free_word(0, WORD3, {1: 10.0, 3: 1.0, 5: 0.0}), reports)
        self.assertEqual((result.phone, result.letter, result.verdict, result.status), (0, 0, Verdict.UNKNOWN, "unknown"))
        self.assertEqual(result.basis, "both_heads_agree_partial")

    def test_partial_missing_expected_vowel_skipped(self) -> None:
        reports = [
            vowel_report("a", False, 1.0, letter="о", letter_margin=1.0),
            vowel_report(None, False, None, letter="о", letter_margin=10.0),
            vowel_report("a", False, 0.0, letter="а", letter_margin=0.0),
        ]
        result = check_stress(WORD3, True, free_word(1, WORD3), reports)
        self.assertEqual((result.verdict, result.status), (Verdict.UNKNOWN, "skipped_vowel"))

    def test_partial_flagged_missing_vowel_skipped(self) -> None:
        reports = [
            vowel_report("a", False, 1.0, letter="о", letter_margin=1.0),
            vowel_report("o", True, 10.0, letter="о", letter_margin=10.0),
            vowel_report(None, False, None, letter="а", letter_margin=0.0, letter_stressed=True),
        ]
        result = check_stress(WORD3, True, free_word(1, WORD3, {1: 1.0, 3: 10.0, 5: 0.0}), reports)
        self.assertEqual((result.verdict, result.status), (Verdict.UNKNOWN, "skipped_vowel"))

    def test_partial_higher_margin_missing_vowel_skipped(self) -> None:
        reports = [
            vowel_report("a", False, 1.0, letter="о", letter_margin=1.0),
            vowel_report("o", True, 10.0, letter="о", letter_margin=10.0),
            vowel_report(None, False, None, letter="а", letter_margin=20.0),
        ]
        result = check_stress(WORD3, True, free_word(1, WORD3, {1: 1.0, 3: 10.0, 5: 20.0}), reports)
        self.assertEqual((result.verdict, result.status), (Verdict.UNKNOWN, "skipped_vowel"))

    def test_partial_single_present_vowel_skipped(self) -> None:
        reports = [
            vowel_report(None, False, None, letter="о", letter_margin=1.0),
            vowel_report("o", True, 10.0, letter="о", letter_margin=10.0),
            vowel_report(None, False, None, letter="а", letter_margin=0.0),
        ]
        result = check_stress(WORD3, True, free_word(1, WORD3), reports)
        self.assertEqual((result.verdict, result.status), (Verdict.UNKNOWN, "skipped_vowel"))

    def test_partial_forced_basis(self) -> None:
        reports = [
            vowel_report("a", False, 1.0, letter="о", letter_margin=1.0),
            vowel_report("o", True, 10.0, letter="о", letter_margin=10.0),
            vowel_report(None, False, None, letter="а", letter_margin=0.0),
        ]
        result = check_stress(WORD3, False, None, reports)
        self.assertEqual((result.phone, result.letter, result.verdict, result.status), (1, 1, Verdict.PASS, "pass"))
        self.assertEqual(result.basis, "both_heads_agree_forced_partial")


if __name__ == "__main__":
    unittest.main()
