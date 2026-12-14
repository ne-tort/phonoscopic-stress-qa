"""Тесты сервисного контракта поверх фасада произношения.

Проверяется только преобразование отчёта ``pronunciation-qa/1`` в конверт
``audio-qa-service/1``: раскладка слов по репликам, смещения для подсветки,
ударение и отсутствие выдуманных phonetic/vowels-полей.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.pronunciation.service_contract import (  # noqa: E402
    build_service_report,
    map_segments,
    segment_tokens,
)
from stress_audio_qa.pronunciation.engine import Analysis, Timings  # noqa: E402


def word(index, text, start, end, *, status="ok", correct=True, severity=None,
         expected=0, observed=0, score=0.9):
    return {
        "index": index,
        "text": text,
        "status": status,
        "startMs": start,
        "endMs": end,
        "stressExpectedVowel": expected,
        "stressObservedVowel": observed,
        "stressCorrect": correct,
        "stressSeverity": severity,
        "stressScore": score,
    }


REPORT = {
    "schemaVersion": "pronunciation-qa/1",
    "model": {"name": "m10-ft-token", "device": "cpu"},
    "audio": {"durationMs": 2400.0},
    "words": [
        word(0, "привет", 0.0, 500.0),
        word(1, "мир", 520.0, 900.0, correct=False, severity="error", observed=1),
        word(2, "как", 1200.0, 1500.0, correct=None, expected=None, observed=None),
        word(3, "дела", 1600.0, 2100.0, status="partial", correct=False, severity="warning"),
    ],
}

SEGMENTS = [
    {"id": "u1", "text": "Привет, мир!"},
    {"id": "u2", "text": "Как дела?"},
]


class FakeQa:
    def __init__(self, report=None):
        self.report = report or REPORT
        self.calls = []

    def analyze_file(self, audio, text, **kwargs):
        self.calls.append((str(audio), text, kwargs))
        return Analysis(
            report=self.report,
            mobile={},
            timings=Timings(decode_ms=4.0, mel_ms=1.0, model_ms=20.0, post_ms=2.0),
            warnings=[],
            free_segments=[],
        )


class SegmentTokensTest(unittest.TestCase):
    def test_tokens_preserve_char_offsets_and_strip_markup(self):
        tokens = segment_tokens("  [шум] При+вет, мир! {sfx-1}")
        self.assertEqual([token.text for token in tokens], ["привет", "мир"])
        self.assertEqual((tokens[0].start, tokens[0].end), (8, 15))
        self.assertEqual((tokens[1].start, tokens[1].end), (17, 20))

    def test_hyphen_and_foreign_are_separate_words(self):
        tokens = segment_tokens("что-то 42 раза")
        self.assertEqual([token.text for token in tokens], ["что", "то", "42", "раза"])

    def test_keep_brackets_is_supported(self):
        tokens = segment_tokens("[реплика] текст", strip_brackets=False)
        self.assertEqual([token.text for token in tokens], ["реплика", "текст"])


class MapSegmentsTest(unittest.TestCase):
    def test_maps_words_to_utterances_and_offsets(self):
        mapping = map_segments(REPORT, SEGMENTS)
        self.assertTrue(mapping["mappingOk"])
        self.assertEqual(mapping["expectedWords"], 4)
        self.assertEqual(mapping["tokens"], 4)
        self.assertEqual([item["index"] for item in mapping["words"]], [0, 1, 2, 3])
        self.assertEqual([item["utteranceId"] for item in mapping["words"]],
                         ["u1", "u1", "u2", "u2"])
        self.assertEqual(mapping["words"][0]["charStart"], 0)
        self.assertEqual(mapping["words"][0]["charEnd"], 6)
        self.assertEqual(mapping["words"][1]["charStart"], 8)
        self.assertEqual(mapping["utterances"]["u1"]["firstWord"], 0)
        self.assertEqual(mapping["utterances"]["u1"]["lastWord"], 1)
        self.assertEqual(mapping["utterances"]["u2"]["firstWord"], 2)

    def test_mismatched_token_count_is_not_ok(self):
        mapping = map_segments(REPORT, [{"id": "u1", "text": "Привет, мир!"}])
        self.assertFalse(mapping["mappingOk"])
        self.assertEqual(mapping["words"], [])

    def test_missing_spans_are_interpolated_and_monotonic(self):
        report = {
            "audio": {"durationMs": 1000.0},
            "words": [
                {"index": 0, "text": "раз", "startMs": None, "endMs": None},
                {"index": 1, "text": "два", "startMs": 400.0, "endMs": 500.0},
                {"index": 2, "text": "три", "startMs": None, "endMs": None},
            ],
        }
        mapping = map_segments(report, [{"id": "u1", "text": "раз два три"}])
        spans = [(item["startMs"], item["endMs"]) for item in mapping["words"]]
        self.assertTrue(all(start < end for start, end in spans))
        self.assertTrue(all(spans[index][0] < spans[index + 1][0]
                            for index in range(len(spans) - 1)))


class BuildServiceReportTest(unittest.TestCase):
    def test_stress_only_fields(self):
        report = build_service_report(REPORT)
        words = {item["index"]: item for item in report["words"]}
        self.assertEqual(words[0]["stress"]["verdict"], "PASS")
        self.assertEqual(words[1]["stress"]["verdict"], "FAIL")
        self.assertEqual(words[1]["stress"]["expected"], 0)
        self.assertEqual(words[1]["stress"]["phone"], 1)
        self.assertEqual(words[2]["stress"]["verdict"], "UNKNOWN")
        self.assertEqual(words[3]["stress"]["verdict"], "UNKNOWN")
        for item in report["words"]:
            self.assertNotIn("phonetic", item)
            self.assertNotIn("sound", item)
        self.assertEqual(words[0]["match"]["status"], "exact")
        self.assertEqual(words[3]["match"]["status"], "substituted")

    def test_warning_severity_is_not_error(self):
        report = build_service_report({
            "words": [word(0, "слово", 0.0, 100.0, correct=False, severity="warning")],
        })
        self.assertEqual(report["words"][0]["stress"]["verdict"], "UNKNOWN")


class AnalyzeSegmentsTest(unittest.TestCase):
    def test_envelope_uses_spoken_text_and_maps_back(self):
        from stress_audio_qa.pronunciation.service_contract import analyze_segments

        qa = FakeQa()
        result = analyze_segments(qa, "take.mp3", [
            {"id": "u1", "text": "Привет, мир!", "spokenText": "Приве́т, мир!"},
            {"id": "u2", "text": "Как дела?"},
        ])
        self.assertTrue(result["ok"])
        self.assertEqual(result["schema"], "audio-qa-service/1")
        self.assertEqual(result["mapping"]["expectedWords"], 4)
        self.assertEqual(result["durationMs"], 2400.0)
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual(result["report"]["schemaVersion"], "pronunciation-qa/1")
        self.assertEqual(result["report"]["words"][1]["stress"]["verdict"], "FAIL")
        self.assertIn("Приве́т, мир!\nКак дела?", qa.calls[0][1])


if __name__ == "__main__":
    unittest.main()
