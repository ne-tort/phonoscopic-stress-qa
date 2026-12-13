"""Reference-conditioned CTC forward и Viterbi без внешних зависимостей."""

from __future__ import annotations

import numpy as np


def _prepare(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank_id: int,
) -> tuple[np.ndarray, list[int]]:
    values = np.asarray(log_probs, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Ожидается непустая матрица [frames, tokens]")
    if not 0 <= blank_id < values.shape[1]:
        raise ValueError("blank_id вне словаря")
    if any(token_id < 0 or token_id >= values.shape[1] for token_id in target_ids):
        raise ValueError("target token вне словаря")
    if blank_id in target_ids:
        raise ValueError("target не должен содержать blank")
    extended = [blank_id]
    for token_id in target_ids:
        extended.extend((int(token_id), blank_id))
    return values, extended


def _shift(values: np.ndarray, offset: int) -> np.ndarray:
    """Сдвиг вправо: ``values[state - offset]``, а в первых ``offset`` состояниях — невозможный переход."""
    return np.concatenate((np.full(offset, -np.inf, dtype=np.float64), values[: max(values.shape[0] - offset, 0)]))


def ctc_forward_score(log_probs: np.ndarray, target_ids: list[int], blank_id: int) -> float:
    """Логарифм суммы вероятностей всех CTC-путей для target_ids.

    Рекуррентность по кадрам векторизована по состояниям: тот же порядок свёртки
    ``logaddexp``, что и посостоятельно, поэтому результат совпадает с ним до последнего бита.
    """
    values, extended = _prepare(log_probs, target_ids, blank_id)
    emission = values[:, extended]
    frames, states = emission.shape
    skip = np.array([state > 1 and token_id != blank_id and token_id != extended[state - 2] for state, token_id in enumerate(extended)])
    previous = np.full(states, -np.inf, dtype=np.float64)
    previous[0] = emission[0, 0]
    if states > 1:
        previous[1] = emission[0, 1]

    for frame in range(1, frames):
        current = np.logaddexp(np.logaddexp(previous, _shift(previous, 1)), np.where(skip, _shift(previous, 2), -np.inf))
        previous = current + emission[frame]

    if states == 1:
        return float(previous[0])
    return float(np.logaddexp(previous[-1], previous[-2]))


def ctc_viterbi(log_probs: np.ndarray, target_ids: list[int], blank_id: int) -> tuple[float, np.ndarray]:
    """Вернуть score и extended-state путь наилучшей CTC-гипотезы.

    Нечётное состояние соответствует фонеме ``(state - 1) // 2``; чётное —
    blank до/после неё. Индексы кадров сохраняются без временной интерпретации.
    """
    values, extended = _prepare(log_probs, target_ids, blank_id)
    states = len(extended)
    emission = values[:, extended]
    backpointers = np.full((values.shape[0], states), -1, dtype=np.int32)
    previous = np.full(states, -np.inf, dtype=np.float64)
    previous[0] = emission[0, 0]
    if states > 1:
        previous[1] = emission[0, 1]

    # Переходы те же, что в построчном цикле, но argmax по состояниям
    # векторизован. Путь и score совпадают с посостоятельным вариантом:
    # np.argmax, как и max(), берёт первый кандидат при равенстве.
    positions = np.arange(states)
    skip = np.array([
        state > 1 and token_id != blank_id and token_id != extended[state - 2]
        for state, token_id in enumerate(extended)
    ], dtype=bool)
    for frame in range(1, values.shape[0]):
        candidates = np.empty((3, states), dtype=np.float64)
        candidates[0] = previous
        candidates[1, 0] = -np.inf
        candidates[1, 1:] = previous[:-1]
        candidates[2, 0] = -np.inf
        if states > 1:
            candidates[2, 1] = -np.inf
        if states > 2:
            candidates[2, 2:] = np.where(skip[2:], previous[:-2], -np.inf)
        else:
            candidates[2, :] = -np.inf
        choice = np.argmax(candidates, axis=0)
        backpointers[frame] = positions - choice
        previous = candidates[choice, positions] + emission[frame]

    final_state = states - 1 if states == 1 or previous[-1] >= previous[-2] else states - 2
    score = float(previous[final_state])
    if not np.isfinite(score):
        raise ValueError("target невозможно выровнять на заданном числе кадров")
    path = np.empty(values.shape[0], dtype=np.int32)
    state = final_state
    for frame in range(values.shape[0] - 1, -1, -1):
        path[frame] = state
        if frame:
            state = int(backpointers[frame, state])
    return score, path


def target_intervals(state_path: np.ndarray, target_length: int) -> list[tuple[int, int]]:
    """Преобразовать extended-state путь в полуоткрытые интервалы кадров target."""
    path = np.asarray(state_path)
    if path.ndim != 1 or path.shape[0] == 0:
        raise ValueError("Ожидается непустой одномерный state path")
    intervals: list[tuple[int, int]] = []
    for target_index in range(target_length):
        frames = np.flatnonzero(path == target_index * 2 + 1)
        if len(frames) == 0:
            raise ValueError(f"target[{target_index}] отсутствует в state path")
        intervals.append((int(frames[0]), int(frames[-1]) + 1))
    return intervals
