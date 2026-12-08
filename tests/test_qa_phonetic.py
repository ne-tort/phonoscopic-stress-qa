from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import inventory  # noqa: E402
from stress_audio_qa.qa import QaEngine, QaOptions, dumps, report_to_dict, validate_report  # noqa: E402
from stress_audio_qa.qa import phonetic  # noqa: E402
from stress_audio_qa.qa.checks import check_stress, check_vowels  # noqa: E402
from stress_audio_qa.qa.engine import _combined_verdict, _stress_summary, _summary  # noqa: E402
from stress_audio_qa.qa.types import (  # noqa: E402
    DiffRow,
    ExpectedWord,
    FreeLetter,
    FreeWord,
    MatchReport,
    PhoneticReport,
    PhoneticSummary,
    QaSummary,
    SoundReport,
    StressReport,
    StressSummary,
    TimedLetter,
    VowelReport,
    WordReport,
)
from stress_audio_qa.verdict import Verdict  # noqa: E402
from tools.qa_audio import EXIT_ERROR, EXIT_FAIL, EXIT_PASS, EXIT_UNKNOWN, _exit_for, _verdict_for  # noqa: E402

from test_qa_engine import FakeModel, analyze  # noqa: E402

VOCAB = inventory.letter_vocab()
VOCAB_SIZE = len(VOCAB)
DISTRACTOR = inventory.letter_blank_id()
WORD = ExpectedWord(0, "привет", 2, 1, "corpus")


def timed(base: str, start: int, frames: int = 2, margin: float | None = None) -> TimedLetter:
    return TimedLetter(
        base, base, start, start + frames,
        start * 20.0, (start + frames) * 20.0, 0.0, margin, None,
    )


def family(letter: str) -> list[int]:
    return [token_id for token_id, token in VOCAB.items() if inventory.base_form(token) == letter]


def score_matrix(probabilities: list[float]) -> np.ndarray:
    """По два кадра на букву: ``p`` массе семейства, ``1-p`` — PAD."""
    rows = len(probabilities) * 2
    matrix = np.full((rows, VOCAB_SIZE), -1000.0, dtype=np.float32)
    for position, probability in enumerate(probabilities):
        ids = family("п")
        frame = matrix[position * 2:(position + 1) * 2]
        frame[:, ids[0]] = math.log(probability)
        frame[:, DISTRACTOR] = math.log(1.0 - probability)
    return matrix


def options(**changes) -> QaOptions:
    base = {"phonetic_min_letters": 4}
    base.update(changes)
    return QaOptions(**base)


def text_letters(count: int) -> list[TimedLetter]:
    return [timed("п", index * 2) for index in range(count)]


def free_word(stress: int, margins: list[float]) -> FreeWord:
    """Свободный разбор «привет» с заданными margin букв."""
    word = "привет"
    vowel_positions = [index for index, char in enumerate(word) if char in "аеёиоуыэюя"]
    stressed_position = vowel_positions[stress]
    letters = tuple(
        FreeLetter(char, char, index, index + 1, 0.0, margins[index], None, index == stressed_position)
        for index, char in enumerate(word)
    )
    return FreeWord(word, letters, 0, len(letters))


class ScoreTests(unittest.TestCase):
    def test_letter_families_join_stressed_forms(self) -> None:
        families = phonetic.letter_families(VOCAB)
        self.assertIn(inventory.letter_vocab()[family("е")[0]], ("е", "е\u0301"))
        self.assertEqual(sorted(families["е"]), sorted(family("е")))
        self.assertEqual(len(families["е"]), 2)
        self.assertEqual(families["п"], family("п"))

    def test_sigmoid_and_softmax(self) -> None:
        self.assertIsNone(phonetic.sigmoid(None))
        self.assertAlmostEqual(phonetic.sigmoid(0.0), 0.5)
        self.assertAlmostEqual(phonetic.sigmoid(2.0), 0.880797, places=6)
        self.assertAlmostEqual(phonetic.sigmoid(-2.0), 0.119203, places=6)
        self.assertEqual(phonetic.softmax([]), [])
        self.assertEqual(phonetic.softmax([0.0, 0.0]), [0.5, 0.5])
        top = phonetic.softmax([0.0, 2.0])
        self.assertAlmostEqual(sum(top), 1.0)
        self.assertGreater(top[1], top[0])

    def test_score_is_mean_of_letter_posteriors(self) -> None:
        values = [0.9, 0.8, 0.7, 0.6]
        report = phonetic.score_letters(
            text_letters(len(values)), score_matrix(values),
            phonetic.letter_families(VOCAB), options(),
        )
        self.assertEqual(report.letters, 4)
        self.assertAlmostEqual(report.score or 0.0, 0.75, places=6)
        self.assertAlmostEqual(report.top1 or 0.0, 1.0)
        self.assertEqual((report.verdict, report.status), (Verdict.UNKNOWN, "unknown"))
        self.assertEqual(report.reason, "borderline_phonetic_score")

    def test_low_score_fails(self) -> None:
        report = phonetic.score_letters(
            text_letters(5), score_matrix([0.3, 0.2, 0.4, 0.1, 0.3]),
            phonetic.letter_families(VOCAB), options(),
        )
        self.assertEqual((report.verdict, report.status), (Verdict.FAIL, "fail"))
        self.assertEqual(report.reason, "low_phonetic_score")

    def test_short_word_is_unknown_even_when_clear(self) -> None:
        report = phonetic.score_letters(
            text_letters(3), score_matrix([0.99, 0.99, 0.99]),
            phonetic.letter_families(VOCAB), options(phonetic_min_letters=10),
        )
        self.assertEqual((report.verdict, report.status), (Verdict.UNKNOWN, "unknown"))
        self.assertEqual(report.reason, "too_short_for_verdict")

    def test_zero_width_letter_is_skipped(self) -> None:
        letters = [timed("п", 0), timed("п", 2, frames=0), timed("п", 2)]
        report = phonetic.score_letters(
            letters, score_matrix([0.9, 0.8]), phonetic.letter_families(VOCAB), options(),
        )
        self.assertEqual(report.letters, 2)
        self.assertAlmostEqual(report.score or 0.0, 0.85, places=6)

    def test_no_scored_letters_is_unknown(self) -> None:
        report = phonetic.score_letters(
            [], np.zeros((2, VOCAB_SIZE), dtype=np.float32),
            phonetic.letter_families(VOCAB), options(),
        )
        self.assertEqual((report.verdict, report.status, report.reason), (Verdict.UNKNOWN, "not_scored", "no_letters"))

    def test_top1_is_fraction_of_best_frames(self) -> None:
        # 0.4 < 0.5 → PAD выигрывает кадр, семейство буквы — нет.
        report = phonetic.score_letters(
            text_letters(2), score_matrix([0.9, 0.4]),
            phonetic.letter_families(VOCAB), options(),
        )
        self.assertAlmostEqual(report.top1 or 0.0, 0.5)


class VerdictTests(unittest.TestCase):
    def test_three_zones(self) -> None:
        self.assertEqual(phonetic.phonetic_verdict(0.90, 10, options()), (Verdict.PASS, "pass", None))
        self.assertEqual(phonetic.phonetic_verdict(0.83, 10, options())[0], Verdict.PASS)
        self.assertEqual(
            phonetic.phonetic_verdict(0.82, 10, options()),
            (Verdict.UNKNOWN, "unknown", "borderline_phonetic_score"),
        )
        self.assertEqual(phonetic.phonetic_verdict(0.49, 10, options())[0], Verdict.FAIL)
        self.assertEqual(phonetic.phonetic_verdict(0.99, 9, options(phonetic_min_letters=10))[2], "too_short_for_verdict")
        self.assertEqual(phonetic.phonetic_verdict(None, 10, options())[0], Verdict.UNKNOWN)

    def test_summary_weights_letters(self) -> None:
        summary = phonetic.summarize_phonetic(
            [
                PhoneticReport(0.9, 1.0, 4, Verdict.PASS, "pass"),
                PhoneticReport(0.7, 0.5, 6, Verdict.UNKNOWN, "unknown", "borderline_phonetic_score"),
            ],
            options(),
        )
        self.assertAlmostEqual(summary.score or 0.0, 0.78, places=6)
        self.assertAlmostEqual(summary.top1 or 0.0, 0.7, places=6)
        self.assertEqual((summary.words, summary.passed, summary.failed, summary.unknown), (2, 1, 0, 1))
        self.assertEqual((summary.verdict, summary.reason), (Verdict.UNKNOWN, "borderline_phonetic_score"))

    def test_summary_fails_on_any_word_fail(self) -> None:
        summary = phonetic.summarize_phonetic(
            [
                PhoneticReport(0.95, 1.0, 10, Verdict.PASS, "pass"),
                PhoneticReport(0.20, 0.0, 4, Verdict.FAIL, "fail", "low_phonetic_score"),
            ],
            options(),
        )
        self.assertEqual((summary.verdict, summary.reason), (Verdict.FAIL, "low_phonetic_score"))
        self.assertEqual(summary.failed, 1)

    def test_summary_without_scored_words(self) -> None:
        summary = phonetic.summarize_phonetic([], options())
        self.assertEqual((summary.verdict, summary.reason), (Verdict.UNKNOWN, "not_scored"))
        self.assertIsNone(summary.score)
        self.assertEqual((summary.words, summary.letters), (0, 0))

    def test_summary_short_words_are_unknown(self) -> None:
        summary = phonetic.summarize_phonetic(
            [PhoneticReport(0.99, 1.0, 3, Verdict.UNKNOWN, "unknown", "too_short_for_verdict")],
            options(phonetic_min_letters=10),
        )
        self.assertEqual((summary.verdict, summary.reason), (Verdict.UNKNOWN, "too_short_for_verdict"))


class StressGateTests(unittest.TestCase):
    def vowel(self, phone: str, stressed: bool, margin: float, letter_margin: float) -> VowelReport:
        return VowelReport(
            letter="и", start_ms=0.0, end_ms=20.0, phone=phone,
            phone_start_ms=0.0, phone_end_ms=20.0, phone_margin=margin, phone_acute=None,
            phone_first_lp=0.0, phone_stressed=stressed, letter_margin=letter_margin,
            letter_acute=None, letter_first_lp=0.0, letter_stressed=stressed,
            expected_stress=1, verdict=Verdict.PASS,
        )

    def reports(self) -> list[VowelReport]:
        return [self.vowel("i", False, 0.0, 0.0), self.vowel("e", True, 10.0, 10.0)]

    def free(self) -> FreeWord:
        margins = [0.0, 0.0, 0.0, 0.0, 10.0, 0.0]
        return free_word(1, margins)

    def test_phonetic_mismatch_gates_stress(self) -> None:
        result = check_stress(
            WORD, True, self.free(), self.reports(),
            phonetic=PhoneticReport(0.2, 0.1, 6, Verdict.FAIL, "fail", "low_phonetic_score"),
            min_phonetic=0.6,
        )
        self.assertEqual(result.verdict, Verdict.UNKNOWN)
        self.assertEqual(result.status, "phonetic_mismatch")
        self.assertEqual(result.basis, "phonetic_gate")
        self.assertIsNotNone(result.phone_distribution)
        self.assertIsNotNone(result.letter_distribution)

    def test_gate_boundary_is_inclusive(self) -> None:
        result = check_stress(
            WORD, True, self.free(), self.reports(),
            phonetic=PhoneticReport(0.6, 0.9, 6, Verdict.UNKNOWN, "unknown"),
            min_phonetic=0.6,
        )
        self.assertEqual(result.verdict, Verdict.PASS)

    def test_missing_phonetic_report_does_not_gate(self) -> None:
        result = check_stress(WORD, True, self.free(), self.reports(), phonetic=None, min_phonetic=0.6)
        self.assertEqual(result.verdict, Verdict.PASS)

    def test_non_exact_word_uses_forced_letter_head(self) -> None:
        result = check_stress(WORD, False, None, self.reports())
        self.assertEqual(result.verdict, Verdict.PASS)
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.basis, "both_heads_agree_forced")

    def test_distributions_reflect_margins(self) -> None:
        result = check_stress(WORD, True, self.free(), self.reports())
        self.assertEqual(len(result.phone_distribution or []), 2)
        # Softmax по margin [0, 10], а не сигмоида каждой.
        self.assertAlmostEqual((result.phone_distribution or [0.0])[1], 0.999955, places=6)
        self.assertAlmostEqual((result.phone_distribution or [0.0])[0], 0.000045, places=6)
        self.assertAlmostEqual(result.phone_top_probability or 0.0, 0.999955, places=6)

    def test_one_missing_margin_leaves_phone_distribution_empty(self) -> None:
        reports = [self.vowel("i", False, None, 0.0), self.vowel("e", True, 10.0, 10.0)]
        result = check_stress(WORD, True, self.free(), reports)
        self.assertIsNone(result.phone_distribution)
        self.assertIsNone(result.phone_top_probability)
        # Буквенная голова полная: None в телефоне её не обнуляет.
        self.assertIsNotNone(result.letter_distribution)
        self.assertAlmostEqual(result.letter_top_probability or 0.0, 0.999955, places=6)


class VowelProbabilityTests(unittest.TestCase):
    def test_probabilities_come_from_margins(self) -> None:
        from test_qa_checks import free_word, letters, phone

        word = ExpectedWord(0, "привет", 2, 1, "corpus")
        phones = [phone("i", 2, margin=0.0), phone("e", 4, margin=2.0)]
        reports, verdict, _ = check_vowels(word, letters(), phones, True, free_word(1))
        self.assertEqual(verdict, Verdict.PASS)
        self.assertAlmostEqual(reports[0].phone_stress_probability or 0.0, 0.5)
        self.assertAlmostEqual(reports[1].phone_stress_probability or 0.0, 0.880797, places=6)
        # В exact-слове буквенная голова берёт margin свободного вывода (0.0).
        self.assertAlmostEqual(reports[0].letter_stress_probability or 0.0, 0.5)


class StressSummaryTests(unittest.TestCase):
    @staticmethod
    def word(index: int, status: str, vowels: int = 2) -> WordReport:
        votes = [
            VowelReport(
                letter="и", start_ms=0.0, end_ms=20.0, phone="i", phone_start_ms=0.0,
                phone_end_ms=20.0, phone_margin=0.0, phone_acute=None, phone_first_lp=0.0,
                phone_stressed=False, letter_margin=0.0, letter_acute=None,
                letter_first_lp=0.0, letter_stressed=False, expected_stress=1,
                verdict=Verdict.PASS,
            )
            for _ in range(vowels)
        ]
        stress = StressReport(
            1, "corpus", 1 if status == "pass" else 0, 1, 1.0, None,
            Verdict.PASS if status == "pass" else (Verdict.FAIL if status == "fail" else Verdict.UNKNOWN),
            status,
        )
        return WordReport(
            index=index, text="привет", start_ms=0.0, end_ms=20.0,
            span_source="recognized", pause_before_ms=0.0, pause_after_ms=0.0,
            vowels=votes, stress=stress,
        )

    def test_accuracy_and_coverage_are_separate(self) -> None:
        words = [self.word(0, "pass"), self.word(1, "fail"), self.word(2, "pass")]
        summary = _stress_summary(words, options())
        self.assertAlmostEqual(summary.accuracy or 0.0, 2 / 3)
        self.assertAlmostEqual(summary.coverage or 0.0, 1.0)
        self.assertEqual((summary.eligible, summary.decided, summary.correct, summary.wrong), (3, 3, 2, 1))
        self.assertEqual((summary.verdict, summary.reason), (Verdict.FAIL, "stress_fail"))

    def test_low_coverage_is_unknown(self) -> None:
        words = [self.word(index, "pass" if index < 7 else "unknown") for index in range(10)]
        summary = _stress_summary(words, options())
        self.assertAlmostEqual(summary.coverage or 0.0, 0.7)
        self.assertAlmostEqual(summary.accuracy or 0.0, 1.0)
        self.assertEqual((summary.verdict, summary.reason), (Verdict.UNKNOWN, "low_stress_coverage"))

    def test_full_coverage_passes(self) -> None:
        summary = _stress_summary([self.word(0, "pass")], options())
        self.assertEqual((summary.verdict, summary.reason), (Verdict.PASS, None))

    def test_without_eligible_words_is_unknown(self) -> None:
        summary = _stress_summary([self.word(0, "unknown", vowels=1)], options())
        self.assertEqual((summary.eligible, summary.decided), (0, 0))
        self.assertEqual((summary.verdict, summary.reason), (Verdict.UNKNOWN, "no_stress_decisions"))

    def test_words_without_index_or_stress_are_ignored(self) -> None:
        absent = self.word(0, "pass")
        absent.index = None
        no_stress = self.word(1, "pass")
        no_stress.stress = None
        summary = _stress_summary([absent, no_stress, self.word(2, "pass")], options())
        self.assertEqual(summary.eligible, 1)

    def test_combined_verdict_priority(self) -> None:
        pass_summary = StressSummary(Verdict.PASS, 1.0, 1.0, 1, 1, 1, 0, 0)
        unknown_summary = StressSummary(Verdict.UNKNOWN, None, 0.5, 2, 1, 1, 0, 1, "low_stress_coverage")
        fail_summary = StressSummary(Verdict.FAIL, 0.5, 1.0, 2, 2, 1, 1, 0, "stress_fail")
        phonetic_pass = PhoneticSummary(Verdict.PASS, 0.9, 1.0, 10, 1, 1, 0, 0)
        phonetic_fail = PhoneticSummary(Verdict.FAIL, 0.3, 0.1, 10, 1, 0, 1, 0, "low_phonetic_score")
        self.assertEqual(_combined_verdict(phonetic_pass, pass_summary), Verdict.PASS)
        self.assertEqual(_combined_verdict(phonetic_pass, unknown_summary), Verdict.UNKNOWN)
        self.assertEqual(_combined_verdict(phonetic_fail, pass_summary), Verdict.FAIL)
        self.assertEqual(_combined_verdict(phonetic_pass, fail_summary), Verdict.FAIL)


class LegacyVerdictTests(unittest.TestCase):
    """Новый контур не переписывает legacy-вердикт строгого текста."""

    def summary(self, status: str) -> QaSummary:
        word = StressSummaryTests.word(0, status)
        word.match = MatchReport("exact", Verdict.PASS, "привет", 0, [], None)
        word.sound = SoundReport(Verdict.PASS, Verdict.PASS)
        if status == "phonetic_mismatch":
            word.stress = StressReport(
                1, "corpus", None, None, None, None, Verdict.UNKNOWN,
                "phonetic_mismatch", "phonetic_gate",
            )
        rows = [DiffRow(0, 0, "exact", Verdict.PASS, "привет", "привет")]
        return _summary([WORD], rows, 1, [word], "ok", options())

    def test_gated_word_does_not_change_text_overall(self) -> None:
        summary = self.summary("phonetic_mismatch")
        self.assertEqual(summary.overall, Verdict.PASS)
        self.assertEqual(summary.stress_unknown, 0)
        self.assertFalse(any(reason["code"].startswith("stress_") for reason in summary.reasons))
        self.assertEqual(summary.verdicts["stress"], Verdict.UNKNOWN)

    def test_plain_unknown_still_makes_text_unknown(self) -> None:
        summary = self.summary("unknown")
        self.assertEqual(summary.overall, Verdict.UNKNOWN)
        self.assertEqual(summary.stress_unknown, 1)


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = QaEngine(FakeModel(), QaOptions())
        self.report = analyze(
            self.engine,
            ["п", "р", "и", "в", "е\u0301", "т"],
            ["p", "r", "i", "v", "e\u0301", "t"],
            "Приве́т",
        )

    def test_new_sections_are_serialized(self) -> None:
        data = report_to_dict(self.report)
        summary = data["summary"]
        self.assertEqual(set(summary["verdicts"]), {"text", "phonetic", "stress", "combined"})
        self.assertEqual(summary["verdicts"]["text"], summary["overall"])
        self.assertIsNotNone(summary["phonetic"])
        self.assertIsNotNone(summary["stress"])
        word = data["words"][0]
        self.assertIsNotNone(word["phonetic"])
        self.assertGreater(word["phonetic"]["letters"], 0)
        self.assertAlmostEqual(word["phonetic"]["percent"], word["phonetic"]["score"] * 100, delta=0.05)
        self.assertEqual(validate_report(data), [])

    def test_stress_probabilities_are_serialized(self) -> None:
        data = report_to_dict(self.report)
        probabilities = [
            vowel[field]
            for word in data["words"] for vowel in word["vowels"]
            for field in ("phoneStressProbability", "letterStressProbability")
        ]
        self.assertTrue(probabilities)
        for value in probabilities:
            self.assertIsNotNone(value)
            self.assertTrue(0.0 <= value <= 1.0)

    def test_validator_catches_combined_mismatch(self) -> None:
        data = report_to_dict(self.report)
        data["summary"]["verdicts"]["combined"] = "PASS"
        data["summary"]["verdicts"]["phonetic"] = "FAIL"
        data["summary"]["verdicts"]["stress"] = "PASS"
        errors = validate_report(data)
        self.assertTrue(any("combined" in error for error in errors))

    def test_validator_catches_stress_summary_counts(self) -> None:
        data = report_to_dict(self.report)
        data["summary"]["stress"]["decided"] = 9
        errors = validate_report(data)
        self.assertTrue(any("decided" in error for error in errors))

    def test_validator_catches_phonetic_summary_counts(self) -> None:
        data = report_to_dict(self.report)
        data["summary"]["phonetic"]["pass"] = 9
        errors = validate_report(data)
        self.assertTrue(any("pass+fail+unknown" in error for error in errors))

    def test_validator_catches_probability_out_of_range(self) -> None:
        data = report_to_dict(self.report)
        data["words"][0]["vowels"][0]["phoneStressProbability"] = 1.5
        errors = validate_report(data)
        self.assertTrue(any("phoneStressProbability" in error for error in errors))

    def test_validator_catches_broken_distribution(self) -> None:
        data = report_to_dict(self.report)
        data["words"][0]["stress"]["phoneDistribution"] = [0.5, 0.4]
        errors = validate_report(data)
        self.assertTrue(any("сумма" in error for error in errors))

    def test_validator_catches_unknown_phonetic_status(self) -> None:
        data = report_to_dict(self.report)
        data["words"][0]["phonetic"]["status"] = "nope"
        errors = validate_report(data)
        self.assertTrue(any("phonetic: status" in error for error in errors))

    def test_validator_requires_text_section(self) -> None:
        data = report_to_dict(self.report)
        data["summary"]["verdicts"].pop("text")
        errors = validate_report(data)
        self.assertTrue(any("verdicts.text" in error for error in errors))

    def test_json_stays_strict(self) -> None:
        text = dumps(self.report)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)


class CliVerdictTests(unittest.TestCase):
    def report(self, verdicts: dict[str, Verdict] | None) -> SimpleNamespace:
        return SimpleNamespace(
            summary=SimpleNamespace(verdicts=verdicts or {}, overall=Verdict.PASS),
        )

    def test_verdict_for_selects_mode(self) -> None:
        report = self.report({"text": Verdict.FAIL, "phonetic": Verdict.PASS, "stress": Verdict.UNKNOWN, "combined": Verdict.UNKNOWN})
        self.assertEqual(_verdict_for(report, "text"), Verdict.FAIL)
        self.assertEqual(_verdict_for(report, "phonetic"), Verdict.PASS)
        self.assertEqual(_verdict_for(report, "stress"), Verdict.UNKNOWN)
        self.assertEqual(_verdict_for(report, "combined"), Verdict.UNKNOWN)

    def test_verdict_for_falls_back_to_overall(self) -> None:
        report = self.report(None)
        self.assertEqual(_verdict_for(report, "combined"), Verdict.PASS)

    def test_exit_code_follows_selected_mode(self) -> None:
        reports = [self.report({"text": Verdict.FAIL, "phonetic": Verdict.PASS, "stress": Verdict.PASS, "combined": Verdict.PASS})]
        self.assertEqual(_exit_for(reports, 0, "text"), EXIT_FAIL)
        self.assertEqual(_exit_for(reports, 0, "combined"), EXIT_PASS)

    def test_default_mode_is_combined(self) -> None:
        reports = [self.report({"text": Verdict.PASS, "phonetic": Verdict.PASS, "stress": Verdict.UNKNOWN, "combined": Verdict.UNKNOWN})]
        self.assertEqual(_exit_for(reports, 0), EXIT_UNKNOWN)
        self.assertEqual(_exit_for(reports, 0, "text"), EXIT_PASS)

    def test_self_check_errors_win(self) -> None:
        reports = [self.report({"combined": Verdict.PASS})]
        self.assertEqual(_exit_for(reports, 1, "combined"), EXIT_ERROR)

    def test_any_fail_wins(self) -> None:
        reports = [
            self.report({"combined": Verdict.UNKNOWN}),
            self.report({"combined": Verdict.FAIL}),
        ]
        self.assertEqual(_exit_for(reports, 0, "combined"), EXIT_FAIL)


if __name__ == "__main__":
    unittest.main()
