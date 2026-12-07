"""Строгие verdict PASS/FAIL/UNKNOWN без подмены неопределённости числом."""

from __future__ import annotations

import math
from enum import Enum


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


def expected_margin_verdict(margin: float, threshold: float) -> Verdict:
    """Интерпретировать margin «ожидаемая гипотеза минус альтернатива»."""
    if threshold < 0 or math.isnan(threshold):
        raise ValueError("threshold должен быть неотрицательным")
    if not math.isfinite(margin) or math.isinf(threshold):
        return Verdict.UNKNOWN
    if margin > threshold:
        return Verdict.PASS
    if margin < -threshold:
        return Verdict.FAIL
    return Verdict.UNKNOWN


def stress_verdict(classification_score: float, expected_stress_vowel: int, threshold: float) -> Verdict:
    """Положительный score выбирает первую гласную, отрицательный — вторую."""
    if expected_stress_vowel not in (0, 1):
        raise ValueError("expected_stress_vowel должен быть 0 или 1")
    margin = classification_score if expected_stress_vowel == 0 else -classification_score
    return expected_margin_verdict(margin, threshold)
