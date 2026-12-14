"""Блочный прогон модели: оценка задержки и деградации при chunked-режиме.

Это **не** потоковая реализация с состоянием: каждый блок выходных кадров
считается отдельным forward'ом по окну «left истории + блок + context
будущего». CMVN берётся по всему файлу, поэтому даже такой режим не является
причинным (онлайн-микрофон так не обработать). Смысл — измерить, сколько
future context нужно модели и какую задержку заплатит инкрементальный прогон
уже известного аудио.

Арифметика перенесена из ``tools/streaming_ablation.py`` без изменений, чтобы
абляция и фасад считали одно и то же.
"""

from __future__ import annotations

import numpy as np
import torch


def normalize_mel(mel: np.ndarray) -> np.ndarray:
    """CMVN по реплике, как в ``probabilities.infer_mel`` (кадров < 50 — те же статистики)."""
    values = np.asarray(mel, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("mel должен быть непустым [frames, mels]")
    mean = values.mean(axis=0)
    std = values.std(axis=0) + 1e-5
    return ((values - mean) / std).astype(np.float32)


@torch.no_grad()
def forward_window(model: torch.nn.Module, mel: np.ndarray, device: torch.device):
    tensor = torch.from_numpy(mel).unsqueeze(0).to(device)
    lengths = torch.tensor([len(mel)], dtype=torch.long, device=device)
    output = model(tensor, lengths)
    frames = int(output.frame_lengths[0])
    return (
        output.fine_logits[0, :frames].float().cpu().numpy(),
        output.stress_logits[0, :frames, 0].float().cpu().numpy(),
    )


def block_inference(
    model: torch.nn.Module,
    mel: np.ndarray,
    subsampling: int,
    context_frames: int,
    left_frames: int,
    device: torch.device,
):
    """Сшить выход по блокам: ``[L истории | блок | C future context]``.

    ``mel`` — уже нормализованный log-mel. Возвращает ``(fine, stress)`` длины
    ``ceil(T / subsampling)`` или ``(None, None)``, если аудио короче двух
    кадров субдискретизации.
    """
    total = (len(mel) + subsampling - 1) // subsampling
    fine_parts, stress_parts = [], []
    block = max(1, context_frames)  # блок выхода равен контексту — минимальная задержка
    for start in range(0, total, block):
        end = min(start + block, total)
        left = max(0, start - left_frames)
        right = min(total, end + context_frames)
        mel_left = left * subsampling
        mel_right = min(len(mel), right * subsampling)
        if mel_right - mel_left < subsampling * 2:
            continue
        fine, stress = forward_window(model, mel[mel_left:mel_right], device)
        offset_left = start - left
        offset_right = offset_left + (end - start)
        fine_parts.append(fine[offset_left:offset_right])
        stress_parts.append(stress[offset_left:offset_right])
    if not fine_parts:
        return None, None
    fine = np.concatenate(fine_parts, axis=0)
    stress = np.concatenate(stress_parts, axis=0)
    if len(fine) < total:
        pad = total - len(fine)
        fine = np.concatenate([fine, np.repeat(fine[-1:], pad, axis=0)], axis=0)
        stress = np.concatenate([stress, np.repeat(stress[-1:], pad)], axis=0)
    return fine[:total], stress[:total]
