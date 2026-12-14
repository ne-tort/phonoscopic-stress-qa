"""Тесты схемы pronunciation-qa/1: сборка, вердикт и self-check."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.evaluation import segments  # noqa: E402
from stress_audio_qa.mobile.assessment import (  # noqa: E402
    ExpectedPhone,
    ExpectedWord,
    assess,
)
from stress_audio_qa.pronunciation.report import (  # noqa: E402
    SCHEMA_VERSION,
    build_report,
    dumps,
    validate_report,
)
from phone_fixtures import BLANK, VOCAB, path, posteriors  # noqa: E402

B, A, I, P, O = 0, 1, 4, 2, 5


def phone(token: str, token_id: int, *, stress: int = -1, final: bool = False, word_index: int = 0) -> ExpectedPhone:
    return ExpectedPhone(token=token, token_id=token_id, word=word_index, stress=stress, word_final=final, next_token=None)


def mobile_report(path_tokens: list[int], phones: list[ExpectedPhone], words: list[ExpectedWord], *, stress: np.ndarray | None = None, unknown: list[int] | None = None) -> dict:
    probabilities, log_probs = posteriors(path_tokens)
    if stress is None:
        stress = np.full(len(path_tokens), -4.0)
    return assess(
        probabilities, log_probs, phones, words,
        frame_ms=20.0,
        stress_probabilities=stress,
        free_segments=segments(log_probs, BLANK),
        id_to_token=VOCAB,
        text="текст",
        unknown_words=unknown or [],
    )


def build(mobile: dict, phones: list[ExpectedPhone], words: list[ExpectedWord], *, stressed: list[str | None] | None = None, text: str = "текст", oov: list[str] | None = None) -> dict:
    _, log_probs = posteriors(path([B, A]))
    free = segments(log_probs, BLANK)
    return build_report(
        mobile=mobile,
        model={"name": "test", "device": "cpu", "threads": 1, "precision": "fp32"},
        audio={"path": "take.wav", "durationMs": 140.0, "sampleRate": 16000, "decoded": "wav"},
        text={
            "raw": text,
            "cleaned": text,
            "ignoredTags": [],
            "coverage": None if not words else round((len(words) - len(oov or [])) / len(words), 6),
            "oovWords": oov or [],
            "stressed": text,
        },
        expected_phones=phones,
        expected_words=words,
        stressed_words=stressed or [None] * len(words),
        free_segments=free,
        id_to_token=VOCAB,
        frame_ms=20.0,
        performance={"decodeMs": 1.0, "melMs": 2.0, "modelMs": 10.0, "postMs": 3.0, "totalMs": 16.0},
        warnings=[],
    )


class BuildReportTests(unittest.TestCase):
    def clean(self) -> tuple[dict, list[ExpectedPhone], list[ExpectedWord]]:
        phones = [phone("b", B), phone("a", A, stress=1, final=True)]
        words = [ExpectedWord("ба", 0, 2)]
        return mobile_report(path([B, A]), phones, words), phones, words

    def test_clean_report_is_valid(self) -> None:
        mobile, phones, words = self.clean()
        report = build(mobile, phones, words, stressed=["ба́"], text="ба")
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["schemaVersion"], SCHEMA_VERSION)
        self.assertEqual(report["verdict"]["status"], "ok")
        self.assertEqual(report["verdict"]["stress"], "ok")
        self.assertFalse(report["verdict"]["calibrated"])
        self.assertEqual(report["words"][0]["stressExpectedVowel"], 0)
        self.assertEqual(report["words"][0]["stressObservedVowel"], 0)
        self.assertTrue(report["words"][0]["stressCorrect"])
        self.assertEqual(report["words"][0]["stressed"], "ба́")
        self.assertEqual(len(report["freePhones"]), 2)
        self.assertEqual(report["freePhones"][0]["token"], "b")
        self.assertEqual(report["performance"]["rtf"], round(16.0 / 140.0, 6))

    def test_single_substitution_is_localized_warning(self) -> None:
        phones = [phone("b", B), phone("a", A, stress=1, final=True)]
        words = [ExpectedWord("ба", 0, 2)]
        report = build(mobile_report(path([B, I]), phones, words), phones, words)
        self.assertEqual(validate_report(report), [])
        # Одиночная внутриклассовая замена не проваливает запись, но остаётся
        # в issues с severity=warning и точной локализацией.
        self.assertEqual(report["verdict"]["status"], "ok")
        self.assertEqual(report["verdict"]["pronunciation"], "ok")
        issue = next(item for item in report["issues"] if item["type"] == "substitution")
        self.assertEqual(issue["severity"], "warning")
        self.assertIsNotNone(issue["startMs"])
        self.assertIsNotNone(issue["endMs"])
        self.assertEqual(issue["observed"], ["i"])

    def test_two_substitutions_in_word_fail_record(self) -> None:
        phones = [
            phone("b", B), phone("a", A, stress=1),
            phone("p", P), phone("i", I, stress=0, final=True),
        ]
        words = [ExpectedWord("бапи", 0, 4)]
        report = build(mobile_report(path([B, I, P, O]), phones, words), phones, words)
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["pronunciation"], "issues")
        self.assertEqual(report["verdict"]["status"], "issues")
        severities = [item["severity"] for item in report["issues"] if item["type"] == "substitution"]
        self.assertTrue(severities)
        self.assertTrue(all(value == "error" for value in severities))

    def test_missing_word_has_estimated_interval(self) -> None:
        phones = [
            phone("b", B, word_index=0), phone("a", A, stress=1, word_index=0),
            phone("p", P, word_index=1), phone("i", I, stress=1, final=True, word_index=1),
        ]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("пи", 2, 4)]
        report = build(mobile_report(path([B, A]), phones, words), phones, words)
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["status"], "issues")
        self.assertEqual(report["verdict"]["completeness"], "issues")
        issue = next(item for item in report["issues"] if item["type"] == "missing_word")
        self.assertIsNotNone(issue["startMs"])
        self.assertIsNotNone(issue["endMs"])
        self.assertEqual(report["words"][1]["status"], "missing")
        self.assertTrue(report["words"][1]["estimated"])

    def test_stress_mismatch_gates_status(self) -> None:
        phones = [
            phone("b", B), phone("a", A, stress=1), phone("b", B), phone("a", A, stress=0, final=True),
        ]
        words = [ExpectedWord("баба", 0, 4)]
        stress = np.full(len(path([B, A, B, A])), -4.0)
        stress[10:12] = 4.0
        report = build(mobile_report(path([B, A, B, A]), phones, words, stress=stress), phones, words)
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["stress"], "issues")
        self.assertEqual(report["verdict"]["status"], "issues")
        self.assertEqual(report["verdict"]["reason"], "stress_mismatch")
        self.assertFalse(report["words"][0]["stressCorrect"])

    def test_low_confidence_stress_mismatch_does_not_gate(self) -> None:
        # Без явной метки расхождение ударения с низкой уверенностью
        # stress-головы — предупреждение, а не вердикт.
        phones = [
            phone("b", B), phone("a", A, stress=1),
            phone("b", B), phone("a", A, stress=0, final=True),
        ]
        words = [ExpectedWord("баба", 0, 4)]
        stress = np.full(len(path([B, A, B, A])), -1.0)
        stress[10:12] = 0.0
        report = build(mobile_report(path([B, A, B, A]), phones, words, stress=stress), phones, words)
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["counts"]["stressMismatches"], 1)
        self.assertEqual(report["counts"]["stressMismatchesError"], 0)
        self.assertEqual(report["verdict"]["stress"], "ok")
        self.assertEqual(report["verdict"]["status"], "ok")
        issue = next(item for item in report["issues"] if item["type"] == "stress")
        self.assertEqual(issue["severity"], "warning")

    def test_missing_word_does_not_make_stress_unknown(self) -> None:
        # Полнота гейтит запись, но ударение проверено на совпавшем слове:
        # одно слово без наблюдения не отменяет вердикт по остальным.
        phones = [
            phone("b", B, word_index=0), phone("a", A, stress=1, final=True, word_index=0),
            phone("p", P, word_index=1), phone("i", I, stress=1, final=True, word_index=1),
        ]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("пи", 2, 4)]
        report = build(mobile_report(path([B, A]), phones, words), phones, words)
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["counts"]["stressEvaluated"], 1)
        self.assertIsNone(report["words"][1]["stressCorrect"])
        self.assertEqual(report["verdict"]["stress"], "ok")
        self.assertEqual(report["verdict"]["status"], "issues")

    def test_oov_word_gives_unknown(self) -> None:
        phones = [phone("b", B), phone("a", A, stress=1, final=True), phone("p", P, word_index=1), phone("i", I, stress=1, final=True, word_index=1)]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("пи", 2, 4)]
        report = build(mobile_report(path([B, A, P, I]), phones, words, unknown=[1]), phones, words, oov=["пи"])
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["status"], "unknown")
        self.assertEqual(report["verdict"]["completeness"], "unknown")
        self.assertEqual(report["verdict"]["reason"], "partial_coverage")

    def test_oov_in_long_record_keeps_ok_verdict(self) -> None:
        # Покрытие 0,8: один OOV не отменяет проверку остальных слов.
        phones = [
            phone("b", B, word_index=0), phone("a", A, stress=1, final=True, word_index=0),
            phone("p", P, word_index=1), phone("a", A, stress=1, final=True, word_index=1),
            phone("b", B, word_index=2), phone("a", A, stress=1, final=True, word_index=2),
            phone("p", P, word_index=3), phone("a", A, stress=1, final=True, word_index=3),
        ]
        words = [
            ExpectedWord("ба", 0, 2),
            ExpectedWord("па", 2, 4),
            ExpectedWord("ба", 4, 6),
            ExpectedWord("па", 6, 8),
            ExpectedWord("дом", 8, 8),
        ]
        report = build(
            mobile_report(path([B, A, P, A, B, A, P, A]), phones, words, unknown=[4]),
            phones, words, oov=["дом"],
        )
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["words"][4]["status"], "unknown")
        self.assertEqual(report["text"]["coverage"], 0.8)
        self.assertEqual(report["verdict"]["completeness"], "ok")
        self.assertEqual(report["verdict"]["status"], "ok")

    def test_oov_does_not_mask_missing_word(self) -> None:
        phones = [
            phone("b", B, word_index=0), phone("a", A, stress=1, word_index=0),
            phone("p", P, word_index=1), phone("i", I, stress=1, word_index=1),
        ]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("пи", 2, 4), ExpectedWord("дом", 4, 4)]
        report = build(mobile_report(path([B, A]), phones, words, unknown=[2]), phones, words, oov=["дом"])
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["status"], "issues")
        self.assertEqual(report["verdict"]["completeness"], "issues")

    def test_no_alignment_is_unknown(self) -> None:
        report = build(mobile_report(path([BLANK]), [], []), [], [])
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["status"], "unknown")
        self.assertEqual(report["verdict"]["pronunciation"], "unknown")
        self.assertEqual(report["verdict"]["completeness"], "unknown")

    def test_extra_speech_has_times(self) -> None:
        phones = [phone("b", B), phone("a", A, stress=1, final=True)]
        words = [ExpectedWord("ба", 0, 2)]
        tokens = [BLANK, B, B, BLANK, A, A, BLANK, I, I, O, O, BLANK]
        report = build(mobile_report(tokens, phones, words), phones, words)
        issue = next(item for item in report["issues"] if item["type"] == "extra_speech")
        self.assertIsNotNone(issue["startMs"])
        self.assertIsNotNone(issue["endMs"])
        self.assertEqual(issue["observed"], ["i", "o"])


class ValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        phones = [phone("b", B), phone("a", A, stress=1, final=True)]
        words = [ExpectedWord("ба", 0, 2)]
        mobile = mobile_report(path([B, A]), phones, words)
        self.report = build(mobile, phones, words)

    def test_valid(self) -> None:
        self.assertEqual(validate_report(self.report), [])

    def test_wrong_schema(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["schemaVersion"] = "audio-qa/1"
        self.assertTrue(validate_report(broken))

    def test_status_must_match_components(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["verdict"]["status"] = "issues"
        self.assertTrue(any("по компонентам" in error for error in validate_report(broken)))

    def test_ok_cannot_hide_error_issue(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["issues"].append({
            "type": "substitution", "word": 0, "text": "ба", "phones": [1], "expected": ["a"],
            "observed": ["i"], "severity": "error", "reason": "test", "startMs": 20.0, "endMs": 40.0,
        })
        self.assertTrue(any("error-issues" in error for error in validate_report(broken)))

    def test_nan_is_rejected(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["performance"]["modelMs"] = float("nan")
        self.assertTrue(any("JSON" in error or "modelMs" in error for error in validate_report(broken)))

    def test_free_phones_must_be_monotonic(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["freePhones"] = [
            {"token": "a", "startMs": 100.0, "endMs": 120.0},
            {"token": "b", "startMs": 20.0, "endMs": 40.0},
        ]
        self.assertTrue(any("freePhones" in error for error in validate_report(broken)))

    def test_phone_times_required(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["phones"][0]["startMs"] = None
        self.assertTrue(any("phones[0]" in error for error in validate_report(broken)))

    def test_dumps_rejects_nan(self) -> None:
        broken = copy.deepcopy(self.report)
        broken["performance"]["rtf"] = float("inf")
        with self.assertRaises(ValueError):
            dumps(broken)


if __name__ == "__main__":
    unittest.main()
