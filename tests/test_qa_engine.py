from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import inventory  # noqa: E402
from stress_audio_qa.qa import QaEngine, QaOptions  # noqa: E402
from stress_audio_qa.qa.report import dumps, report_to_dict, validate_report  # noqa: E402
from stress_audio_qa.verdict import Verdict  # noqa: E402

LETTERS = inventory.letter_vocab()
LETTER_IDS = {token: index for index, token in enumerate(LETTERS.values())}
LETTER_BLANK = inventory.letter_blank_id()
PHONE_TOKENS = ["p", "r", "i", "i\u0301", "v", "e", "e\u0301", "t", "m", "a"]
PHONE_MAP = {index: token for index, token in enumerate(PHONE_TOKENS)}
PHONE_BLANK = len(PHONE_TOKENS)


class FakeModel:
    letter_blank = LETTER_BLANK
    phone_blank = PHONE_BLANK
    extended_id_to_token = PHONE_MAP


def heads(letter_tokens: list[str], phone_tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
    frames = max(len(letter_tokens) * 3 + 1, len(phone_tokens) * 3 + 1, 9)
    letter_lp = np.full((frames, len(LETTERS)), -10.0, dtype=np.float32)
    letter_lp[:, LETTER_BLANK] = 0.0
    for index, token in enumerate(letter_tokens):
        start = index * 3
        letter_lp[start, LETTER_IDS[token]] = 0.0
        letter_lp[start + 1, LETTER_IDS[token]] = 0.0
    phone_lp = np.full((frames, len(PHONE_TOKENS) + 1), -10.0, dtype=np.float32)
    phone_lp[:, PHONE_BLANK] = 0.0
    for index, token in enumerate(phone_tokens):
        start = index * 3
        phone_lp[start, PHONE_TOKENS.index(token)] = 0.0
        phone_lp[start + 1, PHONE_TOKENS.index(token)] = 0.0
    return phone_lp, letter_lp


def analyze(engine: QaEngine, letter_tokens: list[str], phone_tokens: list[str], text: str, meta=None):
    phone_lp, letter_lp = heads(letter_tokens, phone_tokens)
    return engine.analyze_log_probs(phone_lp, letter_lp, letter_lp.shape[0] * 20.0, text, sample_rate=16_000, meta=meta)


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = QaEngine(FakeModel(), QaOptions())

    def test_exact_word_and_stress_pass(self) -> None:
        report = analyze(
            self.engine,
            ["п", "р", "и", "в", "е\u0301", "т"],
            ["p", "r", "i", "v", "e\u0301", "t"],
            "Приве́т",
        )
        word = report.words[0]
        self.assertEqual(word.match.status, "exact")
        self.assertEqual((word.stress.phone, word.stress.letter, word.stress.verdict), (1, 1, Verdict.PASS))
        self.assertEqual(report.summary.overall, Verdict.PASS)
        self.assertEqual(validate_report(report_to_dict(report)), [])

    def test_forced_alignment_does_not_mask_free_substitution(self) -> None:
        report = analyze(
            self.engine,
            ["п", "р", "и", "в", "и", "т"],
            ["p", "r", "i", "v", "i", "t"],
            "Приве́т",
        )
        word = report.words[0]
        self.assertEqual(report.timing["forced"], "ok")
        self.assertEqual(word.match.status, "substituted")
        self.assertEqual(word.match.recognized, "привит")
        self.assertEqual(report.summary.overall, Verdict.FAIL)
        self.assertTrue(any(reason["code"] == "word_substituted" for reason in report.summary.reasons))

    def test_boundary_merge_is_pass_with_warning(self) -> None:
        report = analyze(
            self.engine,
            ["п", "р", "и", "в", "е", "т"],
            ["p", "r", "i", "v", "e", "t"],
            "при вет",
        )
        self.assertEqual([word.match.status for word in report.words], ["boundary_merged", "boundary_merged"])
        self.assertEqual([word.match.warning for word in report.words], ["boundary_merged", "boundary_merged"])
        self.assertEqual(report.summary.overall, Verdict.PASS)
        self.assertEqual(validate_report(report_to_dict(report)), [])

    def test_source_metadata_does_not_change_verdict(self) -> None:
        letters = ["п", "р", "и", "в", "е\u0301", "т"]
        phones = ["p", "r", "i", "v", "e\u0301", "t"]
        tts = analyze(self.engine, letters, phones, "Приве́т", meta={"source": "tts"})
        human = analyze(self.engine, letters, phones, "Приве́т", meta={"source": "human"})
        self.assertEqual(tts.summary.overall, human.summary.overall)
        self.assertEqual(report_to_dict(tts)["summary"], report_to_dict(human)["summary"])

    def test_short_audio_is_unknown(self) -> None:
        report = self.engine.analyze_wave(np.zeros(10, dtype=np.float32), "привет")
        self.assertEqual(report.summary.overall, Verdict.UNKNOWN)
        self.assertEqual(report.summary.reasons[0]["code"], "audio_too_short")
        self.assertEqual(validate_report(report_to_dict(report)), [])

    def test_no_text_is_unknown(self) -> None:
        phone_lp, letter_lp = heads(["п", "р", "и", "в", "е", "т"], ["p", "r", "i", "v", "e", "t"])
        report = self.engine.analyze_log_probs(phone_lp, letter_lp, letter_lp.shape[0] * 20.0, "")
        self.assertEqual(report.summary.overall, Verdict.UNKNOWN)
        self.assertEqual(report.summary.reasons[0]["code"], "no_text")
        self.assertEqual(validate_report(report_to_dict(report)), [])

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.analyze_log_probs(np.zeros((5, 3)), np.zeros((6, 45)), 100.0, "привет")

    def test_deterministic_report(self) -> None:
        first = analyze(self.engine, ["п", "р", "и", "в", "е\u0301", "т"], ["p", "r", "i", "v", "e\u0301", "t"], "Приве́т")
        second = analyze(self.engine, ["п", "р", "и", "в", "е\u0301", "т"], ["p", "r", "i", "v", "e\u0301", "t"], "Приве́т")
        self.assertEqual(report_to_dict(first), report_to_dict(second))

    def test_json_is_strict_and_valid(self) -> None:
        report = analyze(self.engine, ["п", "р", "и", "в", "е\u0301", "т"], ["p", "r", "i", "v", "e\u0301", "t"], "Приве́т")
        payload = json.loads(dumps(report))
        self.assertEqual(payload["schemaVersion"], "audio-qa/1")
        self.assertEqual(validate_report(payload), [])

    def test_validator_catches_pass_with_fail(self) -> None:
        report = analyze(self.engine, ["п", "р", "и", "в", "и", "т"], ["p", "r", "i", "v", "i", "t"], "Приве́т")
        payload = report_to_dict(report)
        payload["summary"]["overall"] = "PASS"
        errors = validate_report(payload)
        self.assertTrue(any("PASS при FAIL" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
