"""Viterbi-выравнивание ожидаемой последовательности с пропусками (skip-DP).

Обычный CTC forced alignment обязан выдать все целевые телефоны: если ученик
пропустил слово, токены всё равно «втискиваются» в оставшиеся кадры, и ошибка
выглядит как замена, а не как пропуск. Здесь разрешена skip-дуга: ожидаемый
телефон можно не произносить, заплатив фиксированную цену ``skip_penalty``.
Путь по-прежнему монотонный, поэтому перестановки слов детектируются отдельно
(по свободному декоду), а пропуски, недоговорённые слова и лишняя речь —
здесь.

Состояния сжатые, без развёрнутого CTC-графа:

* ``inside[j]`` — путь внутри ожидаемого токена ``j`` после кадра ``t``;
* ``between[j]`` — завершены токены ``0..j-1``, кадр ``t`` — blank.

Такой DP не позволяет выдать токен дважды: после выхода из ``inside[j]`` путь
попадает только в ``between[j+1]``. Повторяющиеся соседние токены требуют
blank между ними — как в CTC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLANK_ID = 90


@dataclass(frozen=True)
class BlankRun:
    """Непрерывный участок blank-кадров и средняя вероятность blank на нём."""

    start: int
    end: int  # не включая
    mean_blank_probability: float


@dataclass(frozen=True)
class SkipAlignment:
    """Результат выравнивания с пропусками.

    ``spans[j]`` — ``(start, end)`` кадров токена ``j`` или ``None``, если токен
    пропущен. ``blank_runs`` — все blank-участки; вызывающий решает, какие из
    них считать лишней речью по вероятности blank.
    """

    spans: tuple[tuple[int, int] | None, ...]
    skipped: tuple[int, ...]
    blank_runs: tuple[BlankRun, ...]
    score: float

    @property
    def matched(self) -> int:
        return sum(1 for span in self.spans if span is not None)


def align_with_skips(
    log_probs: np.ndarray,
    target_ids: list[int] | tuple[int, ...],
    *,
    blank_id: int = BLANK_ID,
    skip_penalty: float = 6.0,
) -> SkipAlignment:
    """Выровнять цель по кадрам, разрешив пропускать целевые токены.

    ``log_probs`` — ``[T, V]`` логарифмы вероятностей. ``skip_penalty`` — цена
    одного пропущенного токена в тех же единицах (натуральные логарифмы);
    калибруется на чистых данных так, чтобы нормальные телефоны не пропадали.
    """
    values = np.asarray(log_probs, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Ожидается непустая матрица [frames, tokens]")
    if not 0 <= blank_id < values.shape[1]:
        raise ValueError("blank_id вне словаря")
    tokens = [int(token) for token in target_ids]
    if any(token < 0 or token >= values.shape[1] or token == blank_id for token in tokens):
        raise ValueError("Цель содержит blank или токен вне словаря")
    if skip_penalty < 0:
        raise ValueError("skip_penalty не может быть отрицательной")

    frames = values.shape[0]
    length = len(tokens)
    if length == 0:
        return SkipAlignment(spans=(), skipped=(), blank_runs=_blank_runs(values, np.arange(frames), blank_id), score=float(values[:, blank_id].sum()))

    negative = -np.inf
    between = np.full(length + 1, negative, dtype=np.float64)
    between[0] = 0.0
    inside = np.full(length, negative, dtype=np.float64)

    # u = 0 — до первого кадра; u = frames — после последнего.
    skip_prev = np.full((frames + 1, length + 1), -1, dtype=np.int32)
    start_from_between = np.zeros((frames, length), dtype=bool)
    finish_from_inside = np.zeros((frames, length + 1), dtype=bool)

    def close_skips(state: np.ndarray, u: int) -> None:
        for token in range(1, length + 1):
            candidate = state[token - 1] - skip_penalty
            if candidate > state[token]:
                state[token] = candidate
                skip_prev[u, token] = token - 1

    close_skips(between, 0)

    blank_values = values[:, blank_id]
    for frame in range(frames):
        u = frame + 1
        emission = values[frame, tokens]
        start_from_between[frame] = between[:length] > inside
        inside_new = np.maximum(inside, between[:length]) + emission

        from_inside = np.full(length + 1, negative, dtype=np.float64)
        from_inside[1:] = inside
        finish_from_inside[frame] = from_inside >= between
        between_new = np.maximum(between, from_inside) + blank_values[frame]

        inside = inside_new
        between = between_new
        close_skips(between, u)

    end_inside = inside[length - 1]
    end_between = between[length]
    if end_between >= end_inside:
        score = float(end_between)
        state: tuple[str, int, int] = ("between", length, frames)
    else:
        score = float(end_inside)
        state = ("inside", length - 1, frames)
    if not np.isfinite(score):
        raise ValueError("Выравнивание невозможно: нет конечного пути")

    spans: list[list[int] | None] = [None] * length
    blank_frames: list[int] = []
    layer, index, u = state
    while not (u == 0 and layer == "between" and index == 0):
        if layer == "inside":
            frame = u - 1
            if spans[index] is None:
                spans[index] = [frame, frame + 1]
            else:
                spans[index][0] = min(spans[index][0], frame)
                spans[index][1] = max(spans[index][1], frame + 1)
            started_from_between = bool(start_from_between[frame, index])
            u -= 1
            if started_from_between:
                layer = "between"
            continue
        predecessor = int(skip_prev[u, index])
        if predecessor >= 0:
            index = predecessor
            continue
        if u == 0:
            break
        frame = u - 1
        blank_frames.append(frame)
        finished_from_inside = bool(finish_from_inside[frame, index])
        u -= 1
        if finished_from_inside:
            layer = "inside"
            index -= 1

    result_spans = tuple(None if span is None else (int(span[0]), int(span[1])) for span in spans)
    result_spans = _canonical_repeats(tokens, result_spans)
    skipped = tuple(i for i, span in enumerate(result_spans) if span is None)
    return SkipAlignment(
        spans=result_spans,
        skipped=skipped,
        blank_runs=_blank_runs(values, np.asarray(blank_frames, dtype=np.int64), blank_id),
        score=score,
    )


def _canonical_repeats(tokens: list[int], spans: tuple[tuple[int, int] | None, ...]) -> tuple[tuple[int, int] | None, ...]:
    """Сдвинуть совпавшие спаны к первым из подряд идущих одинаковых токенов.

    Одинаковые соседние телефоны неразличимы: Viterbi может «приписать» кадры
    второму токену, а первый пропустить, хотя акустически это одно и то же.
    Для стабильного отчёта «пропущен последний», а не случайный.
    """
    result = list(spans)
    index = 0
    while index < len(tokens):
        end = index + 1
        while end < len(tokens) and tokens[end] == tokens[index]:
            end += 1
        if end - index > 1:
            group = sorted(span for span in result[index:end] if span is not None)
            for offset in range(end - index):
                result[index + offset] = group[offset] if offset < len(group) else None
        index = end
    return tuple(result)


def _blank_runs(values: np.ndarray, frames: np.ndarray, blank_id: int) -> tuple[BlankRun, ...]:
    """Сгруппировать blank-кадры в непрерывные участки."""
    if frames.size == 0:
        return ()
    ordered = np.sort(frames)
    runs: list[BlankRun] = []
    start = previous = int(ordered[0])
    for value in ordered[1:]:
        frame = int(value)
        if frame == previous + 1:
            previous = frame
            continue
        runs.append(_run(values, start, previous + 1, blank_id))
        start = previous = frame
    runs.append(_run(values, start, previous + 1, blank_id))
    return tuple(runs)


def _run(values: np.ndarray, start: int, end: int, blank_id: int) -> BlankRun:
    probabilities = np.exp(values[start:end, blank_id])
    return BlankRun(start=start, end=end, mean_blank_probability=float(probabilities.mean()))
