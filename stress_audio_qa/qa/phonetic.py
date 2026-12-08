"""Терпимая фонетика и вероятности ударения из сырых log-prob.

Фонетическая оценка не сравнивает буквы орфографически. Ожидаемые буквы
принудительно выравниваются CTC-Viterbi, после чего для каждой буквы берётся
вероятность её *семейства* (обычная и ударная формы). Среднее по буквам слова
почти не падает от нормальной редукции, но резко падает, когда вместо текста
звучит другое слово.

Все числа здесь — сырые постериоры модели. Они не калиброваны под TTS/живую
речь; пороги задаются в :class:`~stress_audio_qa.qa.types.QaOptions`.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from stress_audio_qa import inventory
from stress_audio_qa.verdict import Verdict

from .types import PhoneticReport, PhoneticSummary, QaOptions, TimedLetter


def sigmoid(value: float | None) -> float | None:
    """Парная вероятность из log-шанса; None остаётся None."""
    if value is None:
        return None
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def softmax(values: Iterable[float]) -> list[float]:
    """Устойчивое распределение по значениям; пустой вход — пустой список."""
    items = [float(value) for value in values]
    if not items:
        return []
    top = max(items)
    exponents = [math.exp(value - top) for value in items]
    total = sum(exponents)
    return [value / total for value in exponents]


def letter_families(vocab: dict[int, str]) -> dict[str, list[int]]:
    """Семейства букв: ``е`` → id обычной и ударной формы."""
    result: dict[str, list[int]] = {}
    for token_id, token in vocab.items():
        result.setdefault(inventory.base_form(token), []).append(token_id)
    return result


def _letter_score(
    letter: TimedLetter,
    letter_log_probs: np.ndarray,
    families: dict[str, list[int]],
) -> tuple[float, float] | None:
    ids = families.get(letter.base)
    if not ids or letter.start_frame >= letter.end_frame:
        return None
    frames = letter_log_probs[letter.start_frame:letter.end_frame]
    if frames.size == 0:
        return None
    probabilities = np.exp(frames[:, ids].astype(np.float64)).sum(axis=1)
    probabilities = np.clip(probabilities, 0.0, 1.0)
    top = frames.argmax(axis=1)
    expected = set(ids)
    hit = sum(int(token) in expected for token in top) / len(top)
    return float(probabilities.mean()), float(hit)


def score_letters(
    letters: list[TimedLetter],
    letter_log_probs: np.ndarray,
    families: dict[str, list[int]],
    options: QaOptions,
) -> PhoneticReport:
    """Средний постериор семейства ожидаемых букв и вердикт слова."""
    scores: list[float] = []
    top1: list[float] = []
    for letter in letters:
        result = _letter_score(letter, letter_log_probs, families)
        if result is None:
            continue
        scores.append(result[0])
        top1.append(result[1])
    count = len(scores)
    if count == 0:
        return PhoneticReport(None, None, 0, Verdict.UNKNOWN, "not_scored", "no_letters")
    score = sum(scores) / count
    accuracy = sum(top1) / count
    verdict, status, reason = phonetic_verdict(score, count, options)
    return PhoneticReport(score, accuracy, count, verdict, status, reason)


def phonetic_verdict(score: float | None, letters: int, options: QaOptions) -> tuple[Verdict, str, str | None]:
    """Три зоны вместо бинарного порога: PASS / UNKNOWN / FAIL."""
    if score is None or letters <= 0:
        return Verdict.UNKNOWN, "not_scored", "no_letters"
    if letters < options.phonetic_min_letters:
        return Verdict.UNKNOWN, "unknown", "too_short_for_verdict"
    if score >= options.phonetic_pass_score:
        return Verdict.PASS, "pass", None
    if score < options.phonetic_fail_score:
        return Verdict.FAIL, "fail", "low_phonetic_score"
    return Verdict.UNKNOWN, "unknown", "borderline_phonetic_score"


def summarize_phonetic(reports: list[PhoneticReport], options: QaOptions) -> PhoneticSummary:
    """Сводка по словам: score/top1 взвешены числом букв, счётчики — по словам."""
    scored = [report for report in reports if report.score is not None and report.letters > 0]
    letters = sum(report.letters for report in scored)
    if not scored or letters == 0:
        return PhoneticSummary(Verdict.UNKNOWN, None, None, 0, 0, 0, 0, 0, "not_scored")
    score = sum((report.score or 0.0) * report.letters for report in scored) / letters
    top1 = sum((report.top1 or 0.0) * report.letters for report in scored) / letters
    passed = sum(report.verdict is Verdict.PASS for report in scored)
    failed = sum(report.verdict is Verdict.FAIL for report in scored)
    unknown = len(scored) - passed - failed
    if letters < options.phonetic_min_letters:
        verdict, reason = Verdict.UNKNOWN, "too_short_for_verdict"
    elif score < options.phonetic_fail_score or failed > 0:
        verdict, reason = Verdict.FAIL, "low_phonetic_score"
    elif score >= options.phonetic_pass_score:
        verdict, reason = Verdict.PASS, None
    else:
        verdict, reason = Verdict.UNKNOWN, "borderline_phonetic_score"
    return PhoneticSummary(verdict, score, top1, letters, len(scored), passed, failed, unknown, reason)
