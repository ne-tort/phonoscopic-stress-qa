from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa.types import QaOptions  # noqa: E402
from stress_audio_qa.qa.vad import adjust_word_spans, energy_db, merge_runs, pause_in_gap, silence_runs  # noqa: E402

RATE = 16_000


def tone(seconds: float, amplitude: float = 0.2) -> np.ndarray:
    time = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    return (amplitude * np.sin(2 * np.pi * 220.0 * time)).astype(np.float32)


def wave(*parts: tuple[str, float]) -> np.ndarray:
    chunks = []
    for kind, seconds in parts:
        if kind == "silence":
            chunks.append(np.zeros(int(seconds * RATE), dtype=np.float32))
        else:
            chunks.append(tone(seconds))
    return np.concatenate(chunks)


class EnergyTests(unittest.TestCase):
    def test_silence_and_speech_levels(self) -> None:
        sample = wave(("silence", 0.5), ("tone", 0.5), ("silence", 0.5))
        db, speech, threshold = energy_db(sample)
        self.assertGreater(speech, -40.0)
        self.assertLess(db.min(), threshold)
        self.assertGreater(db.max(), threshold)

    def test_threshold_uses_speech_drop_option(self) -> None:
        sample = wave(("silence", 0.5), ("tone", 0.5), ("silence", 0.5))
        _, _, wide = energy_db(sample, speech_drop_db=30.0)
        _, _, narrow = energy_db(sample, speech_drop_db=10.0)
        self.assertGreater(narrow, wide)

    def test_silence_runs(self) -> None:
        sample = wave(("silence", 0.5), ("tone", 0.3), ("silence", 0.4))
        db, _, threshold = energy_db(sample)
        runs = silence_runs(db, 0.0, 1200.0, threshold)
        self.assertTrue(any(start < 20 and end > 450 for start, end in runs))
        self.assertTrue(any(start > 750 and end > 1150 for start, end in runs))

    def test_merge_runs(self) -> None:
        self.assertEqual(merge_runs([(0.0, 100.0), (150.0, 200.0), (400.0, 500.0)], 60.0), [(0.0, 200.0), (400.0, 500.0)])


class AdjustSpansTests(unittest.TestCase):
    def test_pause_trimming(self) -> None:
        sample = wave(("silence", 0.5), ("tone", 0.3), ("silence", 0.4), ("tone", 0.3), ("silence", 0.5))
        spans = [[500.0, 800.0], [1200.0, 1500.0]]
        adjusted, pauses, info = adjust_word_spans(spans, sample, 2000.0, QaOptions())
        self.assertEqual(len(adjusted), 2)
        self.assertLessEqual(adjusted[0][1], 810.0)
        self.assertGreaterEqual(adjusted[1][0], 1190.0)
        self.assertTrue(any(pause.word_before == 0 and pause.word_after == 1 for pause in pauses))
        self.assertGreaterEqual(max(pause.duration_ms for pause in pauses if pause.word_before == 0), 350.0)
        self.assertIn("speechDb", info)

    def test_short_gap_has_no_pause(self) -> None:
        sample = wave(("tone", 0.5), ("silence", 0.05), ("tone", 0.5))
        spans = [[0.0, 500.0], [550.0, 1050.0]]
        adjusted, pauses, _ = adjust_word_spans(spans, sample, 1050.0, QaOptions())
        self.assertEqual(pauses, [])
        self.assertAlmostEqual(adjusted[0][1], adjusted[1][0], places=1)


if __name__ == "__main__":
    unittest.main()
