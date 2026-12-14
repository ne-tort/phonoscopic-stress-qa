"""Тесты skip-DP: пропуски, повторы, blank-участки и запрет двойной выдачи токена."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.mobile.skip_align import BLANK_ID, align_with_skips  # noqa: E402
from phone_fixtures import BLANK, posteriors  # noqa: E402

B, A, P, I = 0, 1, 2, 4


class SkipAlignmentTests(unittest.TestCase):
    def test_clean_path_has_no_skips(self) -> None:
        _, log_probs = posteriors([BLANK, B, B, BLANK, A, A, BLANK])
        result = align_with_skips(log_probs, [B, A])
        self.assertEqual(result.spans, ((1, 3), (4, 6)))
        self.assertEqual(result.skipped, ())
        self.assertEqual([(run.start, run.end) for run in result.blank_runs], [(0, 1), (3, 4), (6, 7)])

    def test_missing_token_is_skipped(self) -> None:
        _, log_probs = posteriors([BLANK, B, B, BLANK, A, A, BLANK])
        result = align_with_skips(log_probs, [B, P, A])
        self.assertEqual(result.skipped, (1,))
        self.assertIsNone(result.spans[1])
        self.assertEqual(result.spans[0], (1, 3))
        self.assertEqual(result.spans[2], (4, 6))

    def test_all_tokens_skipped_on_silence(self) -> None:
        _, log_probs = posteriors([BLANK] * 6)
        result = align_with_skips(log_probs, [B, A])
        self.assertEqual(result.skipped, (0, 1))
        self.assertEqual(result.matched, 0)

    def test_extra_speech_shows_low_blank_probability(self) -> None:
        _, log_probs = posteriors([BLANK, B, B, BLANK, A, A, A])
        result = align_with_skips(log_probs, [B])
        self.assertEqual(result.skipped, ())
        weak = [run for run in result.blank_runs if run.mean_blank_probability < 0.5]
        self.assertEqual(len(weak), 1)
        self.assertEqual((weak[0].start, weak[0].end), (3, 7))

    def test_repeated_token_needs_blank(self) -> None:
        _, log_probs = posteriors([BLANK, B, B, B, BLANK])
        result = align_with_skips(log_probs, [B, B])
        self.assertEqual(result.skipped, (1,))

    def test_repeated_token_with_blank(self) -> None:
        _, log_probs = posteriors([BLANK, B, B, BLANK, B, B, BLANK])
        result = align_with_skips(log_probs, [B, B])
        self.assertEqual(result.skipped, ())
        self.assertEqual(result.spans, ((1, 3), (4, 6)))

    def test_blank_in_target_is_rejected(self) -> None:
        _, log_probs = posteriors([BLANK, B, BLANK])
        with self.assertRaises(ValueError):
            align_with_skips(log_probs, [B, BLANK_ID])

    def test_token_outside_vocabulary_is_rejected(self) -> None:
        _, log_probs = posteriors([BLANK, B, BLANK])
        with self.assertRaises(ValueError):
            align_with_skips(log_probs, [B, 500])

    def test_negative_skip_penalty_is_rejected(self) -> None:
        _, log_probs = posteriors([BLANK, B, BLANK])
        with self.assertRaises(ValueError):
            align_with_skips(log_probs, [B], skip_penalty=-1.0)

    def test_empty_target_returns_blank_runs(self) -> None:
        _, log_probs = posteriors([BLANK, BLANK])
        result = align_with_skips(log_probs, [])
        self.assertEqual(result.spans, ())
        self.assertEqual(len(result.blank_runs), 1)


if __name__ == "__main__":
    unittest.main()
