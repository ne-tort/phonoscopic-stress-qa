"""Аудио для проверки произношения: WAV без зависимостей, остальное — FFmpeg.

``torchaudio`` без ``torchcodec`` не читает файлы, поэтому WAV разбирается
своим PCM-ридером (``stress_audio_qa.audio.read_wav``), а MP3/M4A/прочее
декодируется внешним FFmpeg в mono 16 кГц. Временный каталог удаляется сразу
после чтения, чтобы пакетный прогон не оставлял мусор.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from stress_audio_qa.audio import read_wav

SAMPLE_RATE = 16_000
WAV_SUFFIXES = (".wav", ".wave")


def decode_audio(source: str | Path, ffmpeg: str = "ffmpeg", sample_rate: int = SAMPLE_RATE) -> tuple[Path, bool]:
    """WAV читается на месте, остальное декодируется FFmpeg во временный WAV.

    Возвращает путь и признак временного файла: вызывающий обязан удалить
    родительский каталог после чтения.
    """
    source = Path(source)
    if source.suffix.lower() in WAV_SUFFIXES:
        return source, False
    directory = Path(tempfile.mkdtemp(prefix="pronunciation-qa-"))
    target = directory / "decoded.wav"
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(target),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        shutil.rmtree(directory, ignore_errors=True)
        tail = (result.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError(f"FFmpeg не декодировал {source}: {' | '.join(tail) or result.returncode}")
    return target, True


def load_wave(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Прочитать PCM WAV в mono float32 16 кГц."""
    waveform, _ = read_wav(path, sample_rate)
    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"Пустое или не моно аудио: {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"В аудио есть NaN/Inf: {path}")
    return values


def load_audio(source: str | Path, ffmpeg: str = "ffmpeg", sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, dict]:
    """Прочитать любой файл в моно 16 кГц и вернуть метаданные для отчёта."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Аудио не найдено: {source}")
    working, temporary = decode_audio(source, ffmpeg=ffmpeg, sample_rate=sample_rate)
    try:
        waveform = load_wave(working, sample_rate=sample_rate)
    finally:
        if temporary:
            shutil.rmtree(working.parent, ignore_errors=True)
    return waveform, {
        "path": str(source),
        "durationMs": round(len(waveform) / sample_rate * 1000.0, 1),
        "sampleRate": sample_rate,
        "decoded": "ffmpeg" if temporary else "wav",
    }
