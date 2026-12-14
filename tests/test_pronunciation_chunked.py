"""Тесты блочного прогона: склейка окон и честный None на коротком аудио."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.pronunciation.chunked import (  # noqa: E402
    block_inference,
    forward_window,
    normalize_mel,
)


class PointwiseModel(torch.nn.Module):
    """Точечная модель: выход кадра зависит только от этого кадра мела.

    Для такой модели блочный прогон обязан совпасть с полным — это проверка
    арифметики склейки, а не качества аппроксимации.
    """

    def forward(self, mel, lengths):
        values = mel[0, ::2, 0]
        frames = len(values)
        fine = torch.zeros((1, frames, 91), dtype=torch.float32)
        fine[0, :, 0] = values
        stress = torch.zeros((1, frames, 1), dtype=torch.float32)
        stress[0, :, 0] = values * 2.0
        return SimpleNamespace(fine_logits=fine, stress_logits=stress, frame_lengths=torch.tensor([frames]))


class ChunkedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.model = PointwiseModel()

    def test_normalize(self) -> None:
        mel = np.stack([np.arange(10), np.arange(10) * 2], axis=1).astype(np.float32)
        normalized = normalize_mel(mel)
        self.assertTrue(np.allclose(normalized.mean(axis=0), 0.0, atol=1e-6))
        self.assertTrue(np.allclose(normalized.std(axis=0), 1.0, atol=1e-5))

    def test_block_equals_full(self) -> None:
        mel = (np.arange(80, dtype=np.float32) / 100.0).reshape(40, 2)
        full_fine, full_stress = forward_window(self.model, mel, self.device)
        block_fine, block_stress = block_inference(
            self.model, mel, subsampling=2, context_frames=4, left_frames=3, device=self.device,
        )
        self.assertIsNotNone(block_fine)
        self.assertEqual(block_fine.shape, full_fine.shape)
        self.assertTrue(np.allclose(block_fine, full_fine))
        self.assertTrue(np.allclose(block_stress, full_stress))

    def test_single_window(self) -> None:
        mel = (np.arange(10, dtype=np.float32) / 100.0).reshape(5, 2)
        fine, stress = block_inference(
            self.model, mel, subsampling=2, context_frames=2, left_frames=0, device=self.device,
        )
        self.assertEqual(fine.shape[0], 3)  # ceil(5 / 2)
        self.assertEqual(stress.shape, (3,))

    def test_too_short_returns_none(self) -> None:
        mel = np.zeros((3, 2), dtype=np.float32)
        fine, stress = block_inference(
            self.model, mel, subsampling=2, context_frames=2, left_frames=0, device=self.device,
        )
        self.assertIsNone(fine)
        self.assertIsNone(stress)


if __name__ == "__main__":
    unittest.main()
