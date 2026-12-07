"""Паузы по энергии сигнала: без VAD-зависимостей и без порогов под источник.

Кадр 20 мс, шаг 10 мс. Порог тишины выбирается из самой записи:
``max(10-й перцентиль + 6 дБ, медиана речи − 30 дБ)``. Это одинаково для TTS,
живой речи и шума: подстраивается уровень записи, а не её происхождение.
Пауза — не менее 100 мс тишины; короткие разрывы склеиваются.
"""

from __future__ import annotations

import numpy as np

from .types import Pause, QaOptions

WIN = 320  # 20 мс при 16 кГц
HOP = 160  # 10 мс


def energy_db(samples: np.ndarray, win: int = WIN, hop: int = HOP, speech_drop_db: float = 30.0) -> tuple[np.ndarray, float, float]:
    """Энергия кадров в дБ, медиана речи и порог тишины."""
    values = np.asarray(samples, dtype=np.float64)
    count = (len(values) - win) // hop + 1 if len(values) >= win else 0
    if count <= 0:
        return np.zeros(0, dtype=np.float64), -120.0, -120.0
    squares = np.concatenate(([0.0], np.cumsum(values * values)))
    starts = np.arange(count) * hop
    rms = np.sqrt(np.maximum((squares[starts + win] - squares[starts]) / win, 1e-14))
    db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    loud = db[db > np.percentile(db, 60)]
    speech = float(np.median(loud)) if len(loud) else -120.0
    threshold = max(float(np.percentile(db, 10)) + 6.0, speech - float(speech_drop_db))
    return db, speech, threshold


def silence_runs(db: np.ndarray, start_ms: float, end_ms: float, threshold: float, hop_ms: float = HOP / 16.0) -> list[tuple[float, float]]:
    """Полуоткрытые интервалы кадров ниже порога внутри ``[start_ms, end_ms)``."""
    first = max(0, int(start_ms / hop_ms))
    last = min(len(db), int(np.ceil(end_ms / hop_ms)))
    if last <= first:
        return []
    mask = db[first:last] < threshold
    runs: list[tuple[float, float]] = []
    run_start: int | None = None
    for offset, silent in enumerate(mask):
        if silent and run_start is None:
            run_start = offset
        elif not silent and run_start is not None:
            runs.append(((first + run_start) * hop_ms, (first + offset) * hop_ms))
            run_start = None
    if run_start is not None:
        runs.append(((first + run_start) * hop_ms, last * hop_ms))
    return runs


def merge_runs(runs: list[tuple[float, float]], max_gap_ms: float) -> list[tuple[float, float]]:
    """Склеить паузы, разделённые коротким не-молчанием."""
    merged: list[tuple[float, float]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= max_gap_ms:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def pause_in_gap(db: np.ndarray, gap_start: float, gap_end: float, threshold: float, options: QaOptions, hop_ms: float = HOP / 16.0) -> tuple[float, float] | None:
    """Самая длинная пауза в промежутке; None — тишины нужной длины нет."""
    if gap_end - gap_start < options.min_pause_ms:
        return None
    runs = merge_runs(silence_runs(db, gap_start, gap_end, threshold, hop_ms), options.merge_pauses_ms)
    longest = max(runs, key=lambda run: run[1] - run[0], default=None)
    if longest is not None and longest[1] - longest[0] >= options.min_pause_ms:
        return longest
    return None


def adjust_word_spans(spans: list[list[float] | None], samples: np.ndarray, duration_ms: float, options: QaOptions) -> tuple[list[list[float] | None], list[Pause], dict[str, float]]:
    """Подрезать границы слов по тишине; вернуть спаны, паузы и параметры VAD.

    Если паузы нет, соседние слова делят промежуток пополам. Ведущая и хвостовая
    тишина убираются из первого/последнего слова и попадают в ``pauses``.
    """
    db, speech, threshold = energy_db(samples, speech_drop_db=options.silence_below_speech_db)
    info = {"speechDb": round(speech, 1), "silenceThresholdDb": round(threshold, 1), "windowMs": 20.0, "hopMs": 10.0}
    result = [None if span is None else [float(span[0]), float(span[1])] for span in spans]
    pauses: list[Pause] = []
    for index in range(len(result) - 1):
        current, following = result[index], result[index + 1]
        if current is None or following is None:
            continue
        if current[1] > following[0]:
            boundary = (current[1] + following[0]) / 2.0
            current[1] = following[0] = boundary
            continue
        pause = pause_in_gap(db, current[1], following[0], threshold, options)
        if pause is not None:
            current[1], following[0] = pause
            pauses.append(Pause(index, index + 1, round(pause[0], 1), round(pause[1], 1), round(pause[1] - pause[0], 1)))
        else:
            boundary = (current[1] + following[0]) / 2.0
            current[1] = following[0] = boundary
    present = [index for index, span in enumerate(result) if span is not None]
    if present:
        first, last = present[0], present[-1]
        leading = pause_in_gap(db, 0.0, result[first][0], threshold, options)
        if leading is not None:
            result[first][0] = leading[1]
            pauses.insert(0, Pause(None, first, round(leading[0], 1), round(leading[1], 1), round(leading[1] - leading[0], 1)))
        trailing = pause_in_gap(db, result[last][1], duration_ms, threshold, options)
        if trailing is not None:
            result[last][1] = trailing[0]
            pauses.append(Pause(last, None, round(trailing[0], 1), round(trailing[1], 1), round(trailing[1] - trailing[0], 1)))
    return result, pauses, info
