from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa import QaEngine, QaOptions  # noqa: E402
from stress_audio_qa.qa.report import dumps, report_to_dict, validate_report  # noqa: E402
from stress_audio_qa.qa.types import QaReport, QaSummary, WordReport  # noqa: E402
from stress_audio_qa.verdict import Verdict  # noqa: E402
from test_qa_engine import FakeModel, analyze  # noqa: E402


class SerializationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = QaEngine(FakeModel(), QaOptions())
        self.report = analyze(
            self.engine,
            ["п", "р", "и", "в", "е\u0301", "т"],
            ["p", "r", "i", "v", "e\u0301", "t"],
            "Приве́т",
        )

    def test_rounding_and_keys(self) -> None:
        data = report_to_dict(self.report)
        self.assertEqual(data["schemaVersion"], "audio-qa/1")
        self.assertEqual(data["summary"]["overall"], "PASS")
        for word in data["words"]:
            for letter in word["letters"]:
                for field in ("startMs", "endMs"):
                    if letter[field] is not None:
                        self.assertEqual(letter[field], round(letter[field], 1))
            self.assertEqual(word["stress"]["basis"], "both_heads_agree")
            self.assertFalse(word["stress"]["calibrated"])

    def test_json_has_no_nan(self) -> None:
        text = dumps(self.report)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)
        json.loads(text)

    def test_non_finite_becomes_null(self) -> None:
        word = WordReport(
            index=0, text="мир", start_ms=math.nan, end_ms=math.inf,
            span_source="recognized", pause_before_ms=math.nan, pause_after_ms=0.0,
        )
        report = QaReport(
            schema="audio-qa/1", model={}, audio={"durationMs": 0.0, "sampleRate": 16000},
            text={"words": 1}, timing={}, words=[word], pauses=[],
            summary=QaSummary(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, Verdict.UNKNOWN, [{"code": "x"}]),
        )
        data = report_to_dict(report)
        self.assertIsNone(data["words"][0]["startMs"])
        self.assertIsNone(data["words"][0]["endMs"])
        self.assertIsNone(data["words"][0]["pauseBeforeMs"])
        self.assertNotIn("NaN", dumps(report))

    def test_validator_reports_broken_pause(self) -> None:
        data = report_to_dict(self.report)
        data["pauses"] = [{"wordBefore": 0, "wordAfter": 1, "startMs": 100.0, "endMs": 50.0, "durationMs": 10.0}]
        errors = validate_report(data)
        self.assertTrue(any("start" in error and "end" in error for error in errors))

    def test_validator_reports_duplicate_index(self) -> None:
        data = report_to_dict(self.report)
        data["words"].append(dict(data["words"][0]))
        errors = validate_report(data)
        self.assertTrue(any("дубликат" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
