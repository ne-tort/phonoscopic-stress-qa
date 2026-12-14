"""Синтетические постериоры для тестов skip-DP и отчёта о произношении."""

from __future__ import annotations

import numpy as np

BLANK = 90
VOCAB = {
    0: "b",
    1: "a",
    2: "p",
    3: "t",
    4: "i",
    5: "o",
    6: "ɐ",
    7: "d",
    8: "k",
    9: "s",
    10: "z",
    11: "e",
    12: "ɛ",
    BLANK: "[BLANK]",
}
SIZE = 91


def posteriors(path: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Вероятности и их логарифмы: на каждом кадре почти вся масса у токена пути."""
    logits = np.full((len(path), SIZE), -8.0)
    for frame, token in enumerate(path):
        logits[frame, token] = 8.0
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities, np.log(probabilities)


def path(tokens: list[int], *, frames: int = 2, gap: int = 1, lead: int = 1, trail: int = 1) -> list[int]:
    """Путь CTC: blank по краям и между токенами; токены занимают по ``frames`` кадров."""
    result = [BLANK] * lead
    for index, token in enumerate(tokens):
        result.extend([token] * frames)
        if index + 1 < len(tokens):
            result.extend([BLANK] * gap)
    result.extend([BLANK] * trail)
    return result
