"""Компактная модель: общий Conformer + fine CTC + frame-level stress.

Один энкодер, две тонкие головы. Модель возвращает логиты, а не вероятности:
softmax/sigmoid и калибровка — в инференс-слое, чтобы обучение и экспорт не
смешивали температуры. Coarse-голова опциональна и добавляется без изменения
энкодера.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from stress_audio_qa.mobile.config import HeadsConfig, ModelConfig, check_budget
from stress_audio_qa.mobile.encoder import ConformerEncoder


class MobileOutput(NamedTuple):
    fine_logits: torch.Tensor  # [B, T', 91]
    stress_logits: torch.Tensor  # [B, T', 1]
    frame_lengths: torch.Tensor  # [B]


class MobilePhonemeModel(nn.Module):
    def __init__(self, config: ModelConfig, n_mels: int, max_frames: int = 4_000) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.encoder = ConformerEncoder(config.encoder, n_mels=n_mels, max_frames=max_frames)
        heads: HeadsConfig = config.heads
        self.fine_dropout = nn.Dropout(config.encoder.dropout)
        self.fine_head = nn.Linear(config.encoder.d_model, heads.fine_vocab_size)
        self.stress_head = nn.Linear(config.encoder.d_model, 1) if heads.stress else None
        self.coarse_head = (
            nn.Linear(config.encoder.d_model, heads.coarse_vocab_size) if heads.coarse_vocab_size is not None else None
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def frame_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        return self.encoder.frame_lengths(mel_lengths)

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor) -> MobileOutput:
        """``mel`` [B,T,F] (уже с CMVN), длины — в кадрах мела."""
        if mel.ndim != 3:
            raise ValueError("Ожидается mel [B, T, F]")
        frames = self.encoder.frame_lengths(mel_lengths)
        max_frames = int(frames.max().item()) if frames.numel() else 0
        # Маска [B, T']: True — валидный кадр после subsampling.
        positions = torch.arange(max_frames, device=mel.device).unsqueeze(0)
        mask = positions < frames.unsqueeze(1)
        hidden, frames = self.encoder(mel, mel_lengths, mask=mask)
        fine_logits = self.fine_head(self.fine_dropout(hidden))
        stress_logits = self.stress_head(hidden) if self.stress_head is not None else hidden.new_zeros(hidden.shape[:2] + (1,))
        return MobileOutput(fine_logits=fine_logits, stress_logits=stress_logits, frame_lengths=frames)


def build_model(config: ModelConfig, max_frames: int = 4_000) -> MobilePhonemeModel:
    """Собрать модель и сразу проверить бюджет параметров.

    Бюджет проверяется по факту ``sum(p.numel())``, а не по проектной формуле:
    ошибка в слое не должна проходить как «почти 12M».
    """
    model = MobilePhonemeModel(config, n_mels=config.frontend.n_mels, max_frames=max_frames)
    check_budget(config, model)
    return model
