from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.features import (  # noqa: E402
    VOWEL_TOKENS,
    estimate_f0,
    estimate_formants,
    expanded_target_vowel_intervals,
    extract_target_vowel_intervals,
)


class TargetIntervalTest(unittest.TestCase):
    def test_fixed_frame_target_vowels(self):
        tokens = ["o", "n̪", "s̪", "k", "ɐ", "z̪", "a", "ɫ", "z̪", "a", "m", "ə", "k", "i", "ʊ", "ʂ", "o", "ɫ"]
        segments = [
            {"token": token, "start_ms": index * 20.0, "end_ms": (index + 1) * 20.0}
            for index, token in enumerate(tokens)
        ]
        intervals = extract_target_vowel_intervals(segments)
        self.assertIn("a", VOWEL_TOKENS)
        self.assertEqual([item["token"] for item in intervals], ["a", "ə"])
        self.assertEqual(intervals[0]["start_frame"], 9)
        self.assertEqual(intervals[1]["end_frame"], 12)

    def test_allows_blank_separated_final_suffix_repeat(self):
        tokens = ["o", "n̪", "s̪", "k", "ɐ", "z̪", "a", "ɫ", "d̪", "o", "m", "ə", "i", "ʊ", "ʂ", "o", "ɫ", "ɫ"]
        segments = [
            {"token": token, "start_ms": index * 20.0, "end_ms": (index + 1) * 20.0}
            for index, token in enumerate(tokens)
        ]
        self.assertEqual([item["token"] for item in extract_target_vowel_intervals(segments)], ["o", "ə"])

    def test_rejects_changed_frame(self):
        segments = [
            {"token": token, "start_ms": index * 20.0, "end_ms": (index + 1) * 20.0}
            for index, token in enumerate(["x"] + ["o"] * 17)
        ]
        with self.assertRaisesRegex(ValueError, "рамк"):
            extract_target_vowel_intervals(segments)


class ExpandedIntervalTest(unittest.TestCase):
    def test_blank_frames_split_between_neighboring_spikes(self):
        spans = [
            ("o", 0, 20), ("n̪", 20, 40), ("s̪", 40, 60), ("k", 60, 80),
            ("ɐ", 80, 100), ("z̪", 100, 120), ("a", 120, 140), ("ɫ", 140, 160),
            ("z̪", 160, 180), ("a", 220, 240), ("m", 280, 300), ("ə", 380, 400),
            ("k", 440, 460), ("i", 460, 480), ("ʊ", 480, 500), ("ʂ", 500, 520),
            ("o", 520, 540), ("ɫ", 540, 560),
        ]
        segments = [
            {"token": token, "start_ms": float(start), "end_ms": float(end)}
            for token, start, end in spans
        ]
        intervals = expanded_target_vowel_intervals(segments, total_frames=40)
        self.assertEqual([item["token"] for item in intervals], ["a", "ə"])
        first, second = intervals
        self.assertEqual((first["start_ms"], first["end_ms"]), (200.0, 260.0))
        self.assertEqual((first["start_frame"], first["end_frame"]), (10, 13))
        self.assertEqual((first["spike_start_ms"], first["spike_end_ms"]), (220.0, 240.0))
        self.assertEqual((second["start_ms"], second["end_ms"]), (340.0, 420.0))
        self.assertEqual((second["start_frame"], second["end_frame"]), (17, 21))

    def test_expanded_intervals_never_shorter_than_spike(self):
        tokens = ["o", "n̪", "s̪", "k", "ɐ", "z̪", "a", "ɫ", "z̪", "a", "m", "ə", "k", "i", "ʊ", "ʂ", "o", "ɫ"]
        segments = [
            {"token": token, "start_ms": index * 20.0, "end_ms": (index + 1) * 20.0}
            for index, token in enumerate(tokens)
        ]
        intervals = expanded_target_vowel_intervals(segments, total_frames=len(tokens))
        for item in intervals:
            self.assertLessEqual(item["start_ms"], item["spike_start_ms"])
            self.assertGreaterEqual(item["end_ms"], item["spike_end_ms"])


class F0Test(unittest.TestCase):
    def test_autocorrelation_f0_on_sine(self):
        sample_rate = 16_000
        time = np.arange(1_600) / sample_rate
        waveform = np.sin(2 * np.pi * 120 * time)
        estimate = estimate_f0(waveform, sample_rate)
        self.assertGreaterEqual(estimate["median_hz"], 118.0)
        self.assertLessEqual(estimate["median_hz"], 122.0)
        self.assertEqual(estimate["voiced_frames"], estimate["frames"])

    def test_silence_reports_unvoiced(self):
        estimate = estimate_f0(np.zeros(1_600, dtype=np.float32), 16_000)
        self.assertIsNone(estimate["median_hz"])
        self.assertEqual(estimate["voiced_frames"], 0)


class FormantTest(unittest.TestCase):
    def test_two_spectral_resonances(self):
        sample_rate = 16_000
        time = np.arange(1_024) / sample_rate
        waveform = np.sin(2 * np.pi * 450 * time) + 0.5 * np.sin(2 * np.pi * 1_000 * time)
        first, second = estimate_formants(waveform, sample_rate)
        self.assertGreater(first, 350)
        self.assertLess(first, 650)
        self.assertGreater(second, 800)
        self.assertLess(second, 1_200)


if __name__ == "__main__":
    unittest.main()
