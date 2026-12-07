"""Выделение целевых гласных в фиксированной фразе и простые акустические признаки."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

PREFIX_TOKENS = ("o", "n̪", "s̪", "k", "ɐ", "z̪", "a", "ɫ")
SUFFIX_TOKENS = ("i", "ʊ", "ʂ", "o", "ɫ")
VOWEL_TOKENS = frozenset(("a", "e", "i", "o", "u", "æ", "ə", "ɛ", "ɐ", "ɨ", "ɪ", "ɵ", "ʉ", "ʊ"))


def extract_target_vowel_intervals(
    segments: list[dict[str, object]],
    frame_seconds: float = 0.02,
) -> list[dict[str, object]]:
    """Найти гласные третьего слова во фразе «Он сказал … и ушёл»."""
    indices = _target_vowel_segment_indices(segments)
    result: list[dict[str, object]] = []
    for index in indices:
        segment = segments[index]
        start_frame = int(round(float(segment["start_ms"]) / (frame_seconds * 1000)))
        end_frame = int(round(float(segment["end_ms"]) / (frame_seconds * 1000)))
        if end_frame <= start_frame:
            raise ValueError("Пустой интервал гласного")
        item = dict(segment)
        item.update({"start_frame": start_frame, "end_frame": end_frame})
        result.append(item)
    return result


def _target_vowel_segment_indices(segments: list[dict[str, object]]) -> list[int]:
    """Индексы гласных целевого слова в полном списке greedy-сегментов."""
    tokens = [str(segment["token"]) for segment in segments]
    if len(tokens) < len(PREFIX_TOKENS) + len(SUFFIX_TOKENS) + 1 or tuple(tokens[:len(PREFIX_TOKENS)]) != PREFIX_TOKENS:
        raise ValueError("Greedy-вывод не совпал с фиксированной рамкой целевой фразы")
    suffix_candidates = [
        index for index in range(len(PREFIX_TOKENS) + 1, len(tokens) - len(SUFFIX_TOKENS) + 1)
        if tuple(tokens[index:index + len(SUFFIX_TOKENS)]) == SUFFIX_TOKENS
    ]
    if not suffix_candidates:
        raise ValueError("Greedy-вывод не совпал с фиксированной рамкой целевой фразы")
    suffix_start = suffix_candidates[-1]
    if any(token != SUFFIX_TOKENS[-1] for token in tokens[suffix_start + len(SUFFIX_TOKENS):]):
        raise ValueError("После суффикса найдены неожиданные токены")
    indices = [
        index for index in range(len(PREFIX_TOKENS), suffix_start)
        if tokens[index] in VOWEL_TOKENS
    ]
    if not indices:
        raise ValueError("В целевом слове не найдено гласных")
    return indices


def expanded_target_vowel_intervals(
    segments: list[dict[str, object]],
    total_frames: int,
    frame_seconds: float = 0.02,
) -> list[dict[str, object]]:
    """Расширить однокадровые CTC-пики гласных до середины соседних blank-разрывов.

    У Phonoscopic argmax-путь колючий: гласный занимает один кадр 20 мс, а соседние
    кадры принадлежат blank. Для акустических признаков (F0, форманты, длительность)
    окно пика бесполезно, поэтому blank-кадры делятся поровну между соседними
    непустыми сегментами. Это эвристика границ, а не forced alignment.
    """
    if total_frames <= 0:
        raise ValueError("total_frames должен быть положительным")
    indices = _target_vowel_segment_indices(segments)
    total_ms = total_frames * frame_seconds * 1000
    result: list[dict[str, object]] = []
    for index in indices:
        segment = segments[index]
        spike_start = float(segment["start_ms"])
        spike_end = float(segment["end_ms"])
        if index > 0:
            start_ms = (float(segments[index - 1]["end_ms"]) + spike_start) / 2
        else:
            start_ms = 0.0
        if index + 1 < len(segments):
            end_ms = (spike_end + float(segments[index + 1]["start_ms"])) / 2
        else:
            end_ms = total_ms
        start_ms = max(0.0, min(start_ms, spike_start))
        end_ms = min(total_ms, max(end_ms, spike_end))
        start_frame = int(round(start_ms / (frame_seconds * 1000)))
        end_frame = int(round(end_ms / (frame_seconds * 1000)))
        if end_frame <= start_frame:
            raise ValueError("Пустой расширенный интервал гласного")
        item = dict(segment)
        item.update({
            "spike_start_ms": spike_start,
            "spike_end_ms": spike_end,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "start_frame": start_frame,
            "end_frame": end_frame,
        })
        result.append(item)
    return result



def estimate_f0(
    waveform: np.ndarray,
    sample_rate: int,
    min_hz: float = 70.0,
    max_hz: float = 400.0,
) -> dict[str, object]:
    """Оценить F0 автокорреляцией; функция является диагностикой, не Praat-эталоном."""
    values = np.asarray(waveform, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or sample_rate <= 0:
        raise ValueError("Ожидается непустой моно-сигнал и положительный sample_rate")
    frame_size = max(2, int(round(sample_rate * 0.04)))
    hop = max(1, int(round(sample_rate * 0.01)))
    min_lag = max(1, int(sample_rate / max_hz))
    max_lag = min(frame_size - 2, int(sample_rate / min_hz))
    frequencies: list[float] = []
    confidences: list[float] = []
    starts = list(range(0, max(0, len(values) - frame_size + 1), hop))
    if not starts and len(values) >= min_lag + 2:
        starts = [0]
        frame_size = len(values)
        max_lag = min(max_lag, frame_size - 2)

    for start in starts:
        frame = values[start:start + frame_size]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 1e-4:
            continue
        frame = (frame - frame.mean()) * np.hanning(len(frame))
        correlation = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
        if correlation[0] <= 1e-12:
            continue
        overlap = np.arange(len(frame), 0, -1, dtype=np.float64)
        normalized = correlation / overlap
        search = normalized[min_lag:max_lag + 1]
        if len(search) == 0:
            continue
        lag = min_lag + int(np.argmax(search))
        confidence = float(normalized[lag] / (correlation[0] / len(frame)))
        if confidence >= 0.5:
            frequencies.append(sample_rate / lag)
            confidences.append(confidence)

    return {
        "median_hz": float(np.median(frequencies)) if frequencies else None,
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "voiced_frames": len(frequencies),
        "frames": len(starts),
    }


def estimate_formants(waveform: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Оценить первые два пика сглаженной спектральной огибающей.

    Это не LPC/Praat: значения служат компактным признаком и требуют отдельной
    проверки на реальных гласных. ``(0, 0)`` означает отсутствие надёжных пиков.
    """
    values = np.asarray(waveform, dtype=np.float64)
    if values.ndim != 1 or len(values) < 16:
        return (0.0, 0.0)
    centered = values - values.mean()
    if np.max(np.abs(centered)) < 1e-8:
        return (0.0, 0.0)
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(len(centered))))
    frequencies = np.fft.rfftfreq(len(centered), 1 / sample_rate)
    spacing = frequencies[1] - frequencies[0]
    envelope = gaussian_filter1d(spectrum, sigma=70 / spacing)
    mask = frequencies >= 250
    peak_indices, _ = find_peaks(envelope[mask], prominence=max(float(envelope.max()) * 0.03, 1e-12))
    peak_indices = peak_indices + int(np.flatnonzero(mask)[0])
    peaks = [float(frequencies[index]) for index in peak_indices if frequencies[index] <= 3500]
    first_candidates = [frequency for frequency in peaks if 250 <= frequency <= 1100]
    if not first_candidates:
        return (0.0, 0.0)
    first = first_candidates[0]
    second_candidates = [frequency for frequency in peaks if first + 150 <= frequency <= 3200]
    if not second_candidates:
        return (first, 0.0)
    return (first, second_candidates[0])


def acoustic_vowel_features(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Длительность, энергия, F0 и грубый спектр одного уже вырезанного гласного."""
    values = np.asarray(waveform, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Пустой фрагмент гласного")
    centered = values - values.mean()
    rms = max(float(np.sqrt(np.mean(centered * centered))), 1e-8)
    f0 = estimate_f0(values, sample_rate)
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(len(centered)))) ** 2
    frequencies = np.fft.rfftfreq(len(centered), 1 / sample_rate)
    total = max(float(spectrum.sum()), 1e-12)
    centroid = float((spectrum * frequencies).sum() / total)
    voiced_ratio = float(f0["voiced_frames"]) / max(1, int(f0["frames"]))
    median_f0 = f0["median_hz"]
    first_formant, second_formant = estimate_formants(values, sample_rate)
    return np.array([
        math.log(len(values) / sample_rate),
        math.log(rms),
        math.log(float(median_f0)) if median_f0 else 0.0,
        voiced_ratio,
        float(f0["mean_confidence"]),
        math.log(max(centroid, 1.0)),
        float(spectrum[(frequencies >= 250) & (frequencies < 1000)].sum() / total),
        float(spectrum[(frequencies >= 1000) & (frequencies < 4000)].sum() / total),
        math.log(first_formant) if first_formant else 0.0,
        math.log(second_formant) if second_formant else 0.0,
    ], dtype=np.float64)
