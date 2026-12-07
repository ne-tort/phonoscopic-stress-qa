"""Детерминированный разбор greedy-выхода CTC."""

from __future__ import annotations

import numpy as np


def greedy_segments(
    log_probs: np.ndarray,
    id_to_token: dict[int, str],
    blank_id: int,
    frame_seconds: float = 0.02,
) -> list[dict[str, object]]:
    """Схлопнуть повторы CTC и вернуть сегменты непустых токенов.

    Средняя вероятность токена — диагностическая величина, а не откалиброванная
    уверенность в ударении или качестве произношения.
    """
    values = np.asarray(log_probs)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Ожидается непустая матрица [frames, tokens]")
    if frame_seconds <= 0:
        raise ValueError("frame_seconds должен быть положительным")

    best_ids = values.argmax(axis=1)
    best_probs = np.exp(values[np.arange(values.shape[0]), best_ids])
    segments: list[dict[str, object]] = []
    start = 0

    for frame in range(1, values.shape[0] + 1):
        if frame < values.shape[0] and best_ids[frame] == best_ids[start]:
            continue
        token_id = int(best_ids[start])
        if token_id != blank_id:
            segments.append({
                "token": id_to_token.get(token_id, f"[ID:{token_id}]"),
                "token_id": token_id,
                "start_ms": round(start * frame_seconds * 1000, 3),
                "end_ms": round(frame * frame_seconds * 1000, 3),
                "mean_token_probability": round(float(best_probs[start:frame].mean()), 6),
                "max_token_probability": round(float(best_probs[start:frame].max()), 6),
            })
        start = frame
    return segments


def transcription(segments: list[dict[str, object]]) -> str:
    """Собрать читаемую строку без утверждения, что это каноническая фонемная запись."""
    text = "".join(str(segment["token"]) for segment in segments)
    return text.replace("|", " ").replace("[UNK]", "�").strip()
