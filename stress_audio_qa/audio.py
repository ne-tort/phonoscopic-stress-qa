"""Минимальное чтение PCM WAV без дополнительных аудиозависимостей."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def read_wav(path: str | Path, target_rate: int = 16_000) -> tuple[np.ndarray, int]:
    """Прочитать PCM WAV в mono float32 и при необходимости передискретизировать."""
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        compression = source.getcomptype()
        raw = source.readframes(source.getnframes())

    if compression != "NONE":
        raise ValueError(f"Поддерживается только несжатый PCM WAV: {path}")
    return read_pcm(raw, channels, sample_width, sample_rate, target_rate, path)


def read_pcm(
    raw: bytes,
    channels: int,
    sample_width: int,
    sample_rate: int,
    target_rate: int = 16_000,
    origin: str = "аудио",
) -> tuple[np.ndarray, int]:
    """Декодировать сырые PCM-кадры WAV (например, из tar) в mono float32 16 кГц."""
    if channels < 1:
        raise ValueError(f"В WAV нет каналов: {origin}")
    if len(raw) % (channels * sample_width):
        raise ValueError(f"Неполный аудиокадр в WAV: {origin}")

    if sample_width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32_768.0
    elif sample_width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        integers = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        integers = np.where(integers & 0x800000, integers - 0x1000000, integers)
        samples = integers.astype(np.float32) / 8_388_608.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2_147_483_648.0
    else:
        raise ValueError(f"Неподдерживаемая разрядность PCM {sample_width * 8}: {origin}")

    mono = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    if sample_rate != target_rate:
        divisor = math.gcd(sample_rate, target_rate)
        mono = resample_poly(mono, target_rate // divisor, sample_rate // divisor).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32), target_rate
