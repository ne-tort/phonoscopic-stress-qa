from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.alignment import (  # noqa: E402
    ctc_forward_score,
    ctc_viterbi,
    target_intervals,
)


def collapse(path: tuple[int, ...], blank_id: int = 0) -> tuple[int, ...]:
    result: list[int] = []
    previous = blank_id
    for token_id in path:
        if token_id != blank_id and token_id != previous:
            result.append(token_id)
        previous = token_id
    return tuple(result)


def brute_score(log_probs: np.ndarray, target: list[int], blank_id: int = 0) -> float:
    scores = []
    for path in itertools.product(range(log_probs.shape[1]), repeat=log_probs.shape[0]):
        if list(collapse(path, blank_id)) == target:
            scores.append(sum(log_probs[frame, token_id] for frame, token_id in enumerate(path)))
    if not scores:
        return -math.inf
    maximum = max(scores)
    return maximum + math.log(sum(math.exp(score - maximum) for score in scores))


def scalar_forward(log_probs: np.ndarray, target: list[int], blank_id: int = 0) -> float:
    """Посостоятельная рекуррентность — эталон для векторизованной по состояниям."""
    values = np.asarray(log_probs, dtype=np.float64)
    extended = [blank_id]
    for token_id in target:
        extended.extend((int(token_id), blank_id))
    states = len(extended)
    previous = np.full(states, -np.inf, dtype=np.float64)
    previous[0] = values[0, blank_id]
    if states > 1:
        previous[1] = values[0, extended[1]]
    for frame in range(1, values.shape[0]):
        current = np.full(states, -np.inf, dtype=np.float64)
        for state, token_id in enumerate(extended):
            score = previous[state]
            if state > 0:
                score = np.logaddexp(score, previous[state - 1])
            if state > 1 and token_id != blank_id and token_id != extended[state - 2]:
                score = np.logaddexp(score, previous[state - 2])
            current[state] = score + values[frame, token_id]
        previous = current
    if states == 1:
        return float(previous[0])
    return float(np.logaddexp(previous[-1], previous[-2]))


class ForwardTest(unittest.TestCase):
    def test_forward_matches_enumeration(self):
        log_probs = np.log(np.array([
            [0.55, 0.35, 0.10],
            [0.30, 0.50, 0.20],
            [0.45, 0.25, 0.30],
        ], dtype=np.float64))
        score = ctc_forward_score(log_probs, [1, 2], blank_id=0)
        self.assertAlmostEqual(score, brute_score(log_probs, [1, 2]), places=12)

    def test_repeated_phone_requires_blank(self):
        log_probs = np.log(np.array([
            [0.05, 0.95],
            [0.90, 0.10],
            [0.05, 0.95],
        ], dtype=np.float64))
        score = ctc_forward_score(log_probs, [1, 1], blank_id=0)
        self.assertAlmostEqual(score, brute_score(log_probs, [1, 1]), places=12)
        self.assertTrue(math.isfinite(score))
        self.assertEqual(ctc_forward_score(log_probs[:2], [1, 1], blank_id=0), -math.inf)

    def test_empty_target_uses_all_blank_path(self):
        log_probs = np.log(np.array([[0.4, 0.6], [0.3, 0.7]], dtype=np.float64))
        expected = float(log_probs[:, 0].sum())
        self.assertAlmostEqual(ctc_forward_score(log_probs, [], blank_id=0), expected, places=12)

    def test_forward_matches_scalar_reference(self):
        # Та же рекуррентность по всем кадрам и состояниям, включая нулевые вероятности и повторы.
        rng = np.random.default_rng(20261204)
        for trial in range(30):
            frames, vocab = int(rng.integers(1, 14)), int(rng.integers(2, 6))
            blank = int(rng.integers(0, vocab))
            log_probs = np.log(rng.dirichlet(np.ones(vocab), size=frames))
            log_probs[rng.random((frames, vocab)) < 0.2] = -np.inf
            target = [int(token) for token in rng.integers(0, vocab, size=int(rng.integers(0, 7))) if token != blank]
            with self.subTest(trial=trial, target=target):
                self.assertAlmostEqual(ctc_forward_score(log_probs, target, blank), scalar_forward(log_probs, target, blank), places=9)


class ViterbiTest(unittest.TestCase):
    def test_viterbi_recovers_repeated_phone_intervals(self):
        log_probs = np.log(np.array([
            [0.05, 0.95],
            [0.95, 0.05],
            [0.05, 0.95],
            [0.80, 0.20],
        ], dtype=np.float64))
        score, states = ctc_viterbi(log_probs, [1, 1], blank_id=0)
        self.assertEqual(states.tolist(), [1, 2, 3, 4])
        self.assertAlmostEqual(score, float(log_probs[0, 1] + log_probs[1, 0] + log_probs[2, 1] + log_probs[3, 0]))
        self.assertEqual(target_intervals(states, target_length=2), [(0, 1), (2, 3)])

    def test_viterbi_empty_target(self):
        log_probs = np.log(np.array([[0.8, 0.2], [0.7, 0.3]], dtype=np.float64))
        score, states = ctc_viterbi(log_probs, [], blank_id=0)
        self.assertEqual(states.tolist(), [0, 0])
        self.assertAlmostEqual(score, float(log_probs[:, 0].sum()))
        self.assertEqual(target_intervals(states, target_length=0), [])


if __name__ == "__main__":
    unittest.main()
