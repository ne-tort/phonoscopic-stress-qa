"""Рантайм лёгкого QA поверх torchaudio: выравнивание целей и мел-спектрограмма.

Обе функции импортируют ``torchaudio`` из тела, поэтому остальной набор с
подменёнными компонентами зелёный и без него. Здесь torchaudio нужен по-настоящему:
без зависимости, объявленной в ``requirements-*.txt``, эти тесты падают вместе
с сервисом, а не вместо него.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.mobile.cache import align_targets, log_mel, make_mel_transform  # noqa: E402


class AlignTargetsTests(unittest.TestCase):
    def test_align_targets_spans(self) -> None:
        log_probs = np.full((20, 91), -12.0, dtype=np.float32)
        log_probs[2:5, 5] = 5.0
        log_probs[8:11, 6] = 5.0
        log_probs[:, 90] = 2.0
        alignment = align_targets(log_probs, [5, 6])
        self.assertEqual(len(alignment.spans), 2)
        self.assertEqual(alignment.coverage, 1.0)
        self.assertTrue(all(end > start for start, end in alignment.spans))


class MelTransformTests(unittest.TestCase):
    def test_log_mel_of_low_tone_is_finite_and_low(self) -> None:
        transform = make_mel_transform(16000, 80, 512, 400, 160, 0.0, 8000.0)
        seconds = np.arange(16000, dtype=np.float32) / 16000
        mel = log_mel(np.sin(2 * np.pi * 220 * seconds), transform)
        # Одна секунда при шаге 160 отсчётов и center=True: 1 + 16000 // 160 кадров.
        self.assertEqual(mel.shape, (101, 80))
        self.assertEqual(mel.dtype, np.float32)
        self.assertTrue(np.isfinite(mel).all())
        # Тон 220 Гц попадает в нижнюю четверть мел-шкалы, а не размазан по спектру.
        self.assertLess(int(mel.max(axis=0).argmax()), 20)


if __name__ == "__main__":
    unittest.main()
