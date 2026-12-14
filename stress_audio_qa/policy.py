"""Политика вердиктов: без доказанной калибровки любой ответ — UNKNOWN.

На корпусе синтезированных пар ни одна конфигурация не достигла пригодной рабочей точки:
на отложенном голосе точность не превзошла случайный уровень. Поэтому политика
по умолчанию — ``uncalibrated_policy()`` с бесконечным порогом, а не порог,
подобранный ради красивого покрытия на calibration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from stress_audio_qa.verdict import Verdict, stress_verdict

Z = 1.959963984540054


@dataclass(frozen=True)
class VerdictPolicy:
    """Порог решающего правила и происхождение калибровки."""

    threshold: float
    calibrated: bool
    source: str

    def check(self, classification_score: float, expected_stress_vowel: int) -> Verdict:
        """Вернуть PASS/FAIL/UNKNOWN; без конечного порога всегда UNKNOWN."""
        return stress_verdict(classification_score, expected_stress_vowel, self.threshold)


def uncalibrated_policy(source: str = "no validated calibration") -> VerdictPolicy:
    """Консервативная политика по умолчанию: любой вход даёт UNKNOWN."""
    return VerdictPolicy(threshold=math.inf, calibrated=False, source=source)


def wilson_upper_bound(errors: int, decisions: int, z: float = Z) -> float:
    """Верхняя 95% Wilson-граница доли ошибок среди решённых записей."""
    if decisions <= 0 or errors < 0 or errors > decisions:
        raise ValueError("Ожидаются 0 <= errors <= decisions и decisions > 0")
    proportion = errors / decisions
    denominator = 1 + z * z / decisions
    center = (proportion + z * z / (2 * decisions)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / decisions + z * z / (4 * decisions * decisions)) / denominator
    return min(1.0, center + half)


@dataclass(frozen=True)
class Calibration:
    """Политика, калиброванная на отложенном сплите, и её опорные числа на нём же."""

    policy: VerdictPolicy
    risk_limit: float
    decisions: int
    errors: int
    coverage: float
    risk_wilson_high: float | None


def apply_policy(samples: Sequence[tuple[float, int]], policy: VerdictPolicy) -> dict[str, Any]:
    """Решения готовой политики на словах: покрытие, риск среди решённых и его верхняя Wilson-граница."""
    verdicts = [policy.check(score, expected) for score, expected in samples]
    decided = sum(verdict != Verdict.UNKNOWN for verdict in verdicts)
    errors = sum(verdict == Verdict.FAIL for verdict in verdicts)
    return {
        "words": len(samples),
        "decisions": decided,
        "errors": errors,
        "coverage": decided / len(samples) if samples else 0.0,
        "risk": errors / decided if decided else None,
        "risk_wilson_high": wilson_upper_bound(errors, decided) if decided else None,
    }


def calibrate_policy(samples: Sequence[tuple[float, int]], risk_limit: float, z: float = Z, source: str = "calibration split") -> Calibration:
    """Наименьший порог, при котором верхняя 95% Wilson-граница риска на calibration не выше лимита.

    ``samples`` — ``(score, верная гласная)`` слов ровно с двумя гласными: положительный
    score выбирает первую гласную, отрицательный — вторую. Кандидаты — 0 и модули score;
    слово решено, когда |score| строго больше порога — как в :meth:`VerdictPolicy.check`.
    Если ни один порог не доказывает риск — политика без калибровки: любой вход даёт UNKNOWN.
    """
    for threshold in sorted({0.0, *(abs(score) for score, _ in samples if math.isfinite(score))}):
        outcome = apply_policy(samples, VerdictPolicy(threshold, True, source))
        if outcome["decisions"] and outcome["risk_wilson_high"] <= risk_limit:
            return Calibration(VerdictPolicy(threshold, True, source), risk_limit, outcome["decisions"], outcome["errors"], outcome["coverage"], outcome["risk_wilson_high"])
    return Calibration(uncalibrated_policy(source), risk_limit, 0, 0, 0.0, None)


def policy_from_report(path: Path, z: float = Z) -> VerdictPolicy:
    """Прочитать выбранный порог из report.json обучения stress-головы.

    Конечный порог сам по себе не доказывает калибровку: риск, измеренный на
    одной-двух решённых записях calibration, статистически пуст. Политика
    признаётся калиброванной, только если верхняя 95% Wilson-граница риска на
    calibration не превышает лимит из отчёта. Иначе — UNKNOWN-first.
    """
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    selection = report.get("selection") or {}
    threshold = float(selection.get("selected_threshold", math.inf))
    if math.isnan(threshold) or threshold < 0:
        raise ValueError("Некорректный selected_threshold в отчёте")
    calibrated_metrics = selection.get("calibration_at_selected_threshold") or {}
    decisions = int(calibrated_metrics.get("decisions") or 0)
    errors = int(calibrated_metrics.get("errors") or 0)
    risk_limit = float(report.get("risk_limit_on_calibration", 0.1))
    if not math.isfinite(threshold) or decisions <= 0:
        return uncalibrated_policy(source=str(path))
    if wilson_upper_bound(errors, decisions, z) > risk_limit:
        return uncalibrated_policy(source=str(path))
    return VerdictPolicy(threshold=threshold, calibrated=True, source=str(path))
