"""Сериализация отчёта и self-check инвариантов.

JSON — единственный формат обмена. Округление фиксировано: миллисекунды до 0.1,
log-шансы и запасы до 0.001; ``NaN``/``Infinity`` не попадают в файл (становятся
``null``, а валидатор называет обязательные пропуски). Самопроверка не
восстанавливает вердикт «по числам», а проверяет согласованность структуры:
монотонность, ссылки пауз, счётчики и то, что PASS не прячет FAIL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from stress_audio_qa.verdict import Verdict

from .types import (
    MS_DIGITS,
    SCORE_DIGITS,
    QaReport,
    WordReport,
)

STATUSES = {
    "exact", "substituted", "missing", "extra",
    "boundary_merged", "boundary_split", "boundary_rewrapped", "unsupported",
    "not_analyzed", "audio_too_short", "audio_too_long", "audio_invalid",
    "no_text", "analysis_failed",
}
SPAN_SOURCES = {"recognized", "forced", "boundary", "none"}
STRESS_STATUSES = {
    "pass", "fail", "unknown", "not_applicable", "not_provided",
    "skipped_word", "skipped_vowel", "phonetic_mismatch",
}
STRESS_BASES = {
    "both_heads_agree", "both_heads_agree_forced", "phonetic_gate",
    "both_heads_agree_partial", "both_heads_agree_forced_partial",
}


def _num(value: Any, digits: int) -> float | None:
    """Округлить конечное число; всё нечисловое и не-конечное — None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    result = round(number, digits)
    return 0.0 if result == 0 else result


def _ms(value: Any) -> float | None:
    return _num(value, MS_DIGITS)


def _score(value: Any) -> float | None:
    return _num(value, SCORE_DIGITS)


def _prob(value: Any) -> float | None:
    """Вероятность/постериор: 6 знаков, чтобы не терять редкие классы."""
    return _num(value, 6)


def _percent(value: Any) -> float | None:
    """Доля 0..1 → проценты с одним знаком."""
    number = _num(value, 6)
    return None if number is None else round(number * 100.0, 1)


def _verdict(value: Verdict | str | None) -> str | None:
    if value is None:
        return None
    return value.value if isinstance(value, Verdict) else str(value)


def _letter(letter) -> dict[str, Any]:
    return {
        "token": letter.token,
        "base": letter.base,
        "startFrame": int(letter.start_frame),
        "endFrame": int(letter.end_frame),
        "startMs": _ms(letter.start_ms),
        "endMs": _ms(letter.end_ms),
        "firstLp": _score(letter.first_lp),
        "margin": _score(letter.margin),
        "acute": _score(letter.acute),
    }


def _phone(phone) -> dict[str, Any]:
    return {
        "token": phone.token,
        "base": phone.base,
        "stressed": bool(phone.stressed),
        "startFrame": int(phone.start_frame),
        "endFrame": int(phone.end_frame),
        "startMs": _ms(phone.start_ms),
        "endMs": _ms(phone.end_ms),
        "segmentStartMs": _ms(phone.segment_start_ms),
        "segmentEndMs": _ms(phone.segment_end_ms),
        "peakMs": _ms(phone.peak_ms),
        "firstLp": _score(phone.first_lp),
        "margin": _score(phone.margin),
        "acute": _score(phone.acute),
        "wordIndex": phone.word_index,
    }


def _vowel(vowel) -> dict[str, Any]:
    return {
        "letter": vowel.letter,
        "startMs": _ms(vowel.start_ms),
        "endMs": _ms(vowel.end_ms),
        "phone": vowel.phone,
        "phoneStartMs": _ms(vowel.phone_start_ms),
        "phoneEndMs": _ms(vowel.phone_end_ms),
        "phoneMargin": _score(vowel.phone_margin),
        "phoneAcute": _score(vowel.phone_acute),
        "phoneFirstLp": _score(vowel.phone_first_lp),
        "phoneStressed": vowel.phone_stressed,
        "letterMargin": _score(vowel.letter_margin),
        "letterAcute": _score(vowel.letter_acute),
        "letterFirstLp": _score(vowel.letter_first_lp),
        "letterStressed": bool(vowel.letter_stressed),
        "expectedStress": vowel.expected_stress,
        "verdict": _verdict(vowel.verdict),
        "reason": vowel.reason,
        "phoneStressProbability": _prob(vowel.phone_stress_probability),
        "letterStressProbability": _prob(vowel.letter_stress_probability),
    }


def _consonant(consonant) -> dict[str, Any]:
    return {
        "letter": consonant.letter,
        "status": consonant.status,
        "startMs": _ms(consonant.start_ms),
        "endMs": _ms(consonant.end_ms),
        "phones": list(consonant.phones),
        "expectedFamilies": list(consonant.expected_families),
    }


def _syllable(syllable) -> dict[str, Any]:
    return {
        "startMs": _ms(syllable.start_ms),
        "endMs": _ms(syllable.end_ms),
        "vowel": syllable.vowel,
        "phone": syllable.phone,
        "stressed": syllable.stressed,
        "phones": list(syllable.phones),
    }


def _word(word: WordReport) -> dict[str, Any]:
    result: dict[str, Any] = {
        "index": word.index,
        "text": word.text,
        "startMs": _ms(word.start_ms),
        "endMs": _ms(word.end_ms),
        "spanSource": word.span_source,
        "pauseBeforeMs": _ms(word.pause_before_ms),
        "pauseAfterMs": _ms(word.pause_after_ms),
        "letters": [_letter(letter) for letter in word.letters],
        "phones": [_phone(phone) for phone in word.phones],
        "vowels": [_vowel(vowel) for vowel in word.vowels],
        "syllables": [_syllable(syllable) for syllable in word.syllables],
        "syllablesComplete": bool(word.syllables_complete),
        "warnings": list(word.warnings),
    }
    if word.match is not None:
        result["match"] = {
            "status": word.match.status,
            "verdict": _verdict(word.match.verdict),
            "recognized": word.match.recognized,
            "distance": word.match.distance,
            "ops": list(word.match.ops),
            "warning": word.match.warning,
        }
    else:
        result["match"] = None
    if word.stress is not None:
        result["stress"] = {
            "expected": word.stress.expected,
            "expectedSource": word.stress.expected_source,
            "phone": word.stress.phone,
            "letter": word.stress.letter,
            "confidence": _score(word.stress.confidence),
            "confidenceKind": word.stress.confidence_kind,
            "verdict": _verdict(word.stress.verdict),
            "status": word.stress.status,
            "basis": word.stress.basis,
            "calibrated": bool(word.stress.calibrated),
            "phoneDistribution": None if word.stress.phone_distribution is None else [_prob(value) for value in word.stress.phone_distribution],
            "letterDistribution": None if word.stress.letter_distribution is None else [_prob(value) for value in word.stress.letter_distribution],
            "phoneTopProbability": _prob(word.stress.phone_top_probability),
            "letterTopProbability": _prob(word.stress.letter_top_probability),
        }
    else:
        result["stress"] = None
    if word.sound is not None:
        result["sound"] = {
            "vowelsVerdict": _verdict(word.sound.vowels_verdict),
            "consonantsVerdict": _verdict(word.sound.consonants_verdict),
            "experimental": bool(word.sound.experimental),
            "consonants": [_consonant(item) for item in word.sound.consonants],
            "warnings": list(word.sound.warnings),
        }
    else:
        result["sound"] = None
    if word.phonetic is not None:
        result["phonetic"] = {
            "score": _prob(word.phonetic.score),
            "percent": _percent(word.phonetic.score),
            "top1": _prob(word.phonetic.top1),
            "top1Percent": _percent(word.phonetic.top1),
            "letters": word.phonetic.letters,
            "verdict": _verdict(word.phonetic.verdict),
            "status": word.phonetic.status,
            "reason": word.phonetic.reason,
        }
    else:
        result["phonetic"] = None
    return result


def report_to_dict(report: QaReport) -> dict[str, Any]:
    """Собрать JSON-представление отчёта с фиксированным округлением."""
    pauses = [
        {
            "wordBefore": pause.word_before,
            "wordAfter": pause.word_after,
            "startMs": _ms(pause.start_ms),
            "endMs": _ms(pause.end_ms),
            "durationMs": _ms(pause.duration_ms),
        }
        for pause in report.pauses
    ]
    summary = report.summary
    return {
        "schemaVersion": report.schema,
        "model": dict(report.model),
        "audio": dict(report.audio),
        "text": dict(report.text),
        "timing": dict(report.timing),
        "words": [_word(word) for word in report.words],
        "pauses": pauses,
        "summary": {
            "words": summary.words,
            "recognizedWords": summary.recognized_words,
            "exact": summary.exact,
            "substituted": summary.substituted,
            "missing": summary.missing,
            "extra": summary.extra,
            "boundary": summary.boundary,
            "unsupported": summary.unsupported,
            "vowelFails": summary.vowel_fails,
            "stressPass": summary.stress_pass,
            "stressFail": summary.stress_fail,
            "stressUnknown": summary.stress_unknown,
            "overall": _verdict(summary.overall),
            "reasons": list(summary.reasons),
            "phonetic": None if summary.phonetic is None else {
                "verdict": _verdict(summary.phonetic.verdict),
                "score": _prob(summary.phonetic.score),
                "percent": _percent(summary.phonetic.score),
                "top1": _prob(summary.phonetic.top1),
                "top1Percent": _percent(summary.phonetic.top1),
                "letters": summary.phonetic.letters,
                "words": summary.phonetic.words,
                "pass": summary.phonetic.passed,
                "fail": summary.phonetic.failed,
                "unknown": summary.phonetic.unknown,
                "reason": summary.phonetic.reason,
            },
            "stress": None if summary.stress is None else {
                "verdict": _verdict(summary.stress.verdict),
                "accuracyPercent": _percent(summary.stress.accuracy),
                "coveragePercent": _percent(summary.stress.coverage),
                "eligible": summary.stress.eligible,
                "decided": summary.stress.decided,
                "correct": summary.stress.correct,
                "wrong": summary.stress.wrong,
                "unknown": summary.stress.unknown,
                "reason": summary.stress.reason,
            },
            "verdicts": None if not summary.verdicts else {
                key: _verdict(value) for key, value in summary.verdicts.items()
            },
        },
        "warnings": list(report.warnings),
        "meta": report.meta,
    }


def dumps(report: QaReport, indent: int = 2) -> str:
    """JSON-строка; NaN/Infinity запрещены, не-ASCII сохраняется как есть."""
    return json.dumps(report_to_dict(report), ensure_ascii=False, allow_nan=False, indent=indent)


def write(report: QaReport, path: str | Path, indent: int = 2) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(report, indent=indent) + "\n", encoding="utf-8")
    return target


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _check_time_pair(errors: list[str], label: str, start: Any, end: Any, required: bool = False) -> None:
    if start is None and end is None:
        if required:
            errors.append(f"{label}: нет времени")
        return
    if not (_is_number(start) and _is_number(end)):
        errors.append(f"{label}: время не число")
        return
    if start > end:
        errors.append(f"{label}: start {start} > end {end}")


def _check_letters(errors: list[str], label: str, letters: Any, text: str | None) -> None:
    if not isinstance(letters, list):
        errors.append(f"{label}: letters не список")
        return
    previous_end = -1
    for position, letter in enumerate(letters):
        item = f"{label}.letters[{position}]"
        if not isinstance(letter, dict):
            errors.append(f"{item}: не объект")
            continue
        if not isinstance(letter.get("token"), str) or not isinstance(letter.get("base"), str):
            errors.append(f"{item}: token/base не строки")
        start, end = letter.get("startFrame"), letter.get("endFrame")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end):
            errors.append(f"{item}: неверные кадры {start}..{end}")
        elif start < previous_end:
            errors.append(f"{item}: кадры не монотонны")
        else:
            previous_end = end
        _check_time_pair(errors, item, letter.get("startMs"), letter.get("endMs"))
        for field in ("firstLp", "margin", "acute"):
            value = letter.get(field)
            if value is not None and not _is_number(value):
                errors.append(f"{item}.{field}: не число")
    if text is not None and len(letters) != len(text):
        errors.append(f"{label}: букв {len(letters)}, в тексте {len(text)}")


def _check_phones(errors: list[str], label: str, phones: Any) -> None:
    if not isinstance(phones, list):
        errors.append(f"{label}: phones не список")
        return
    for position, phone in enumerate(phones):
        item = f"{label}.phones[{position}]"
        if not isinstance(phone, dict):
            errors.append(f"{item}: не объект")
            continue
        if not isinstance(phone.get("token"), str) or not isinstance(phone.get("base"), str):
            errors.append(f"{item}: token/base не строки")
        start, end = phone.get("startFrame"), phone.get("endFrame")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end):
            errors.append(f"{item}: неверные кадры {start}..{end}")
        _check_time_pair(errors, item, phone.get("startMs"), phone.get("endMs"))
        _check_time_pair(errors, item + ".segment", phone.get("segmentStartMs"), phone.get("segmentEndMs"))
        peak = phone.get("peakMs")
        if peak is not None and not _is_number(peak):
            errors.append(f"{item}.peakMs: не число")
        for field in ("firstLp", "margin", "acute"):
            value = phone.get(field)
            if value is not None and not _is_number(value):
                errors.append(f"{item}.{field}: не число")


def _check_vowels(errors: list[str], label: str, vowels: Any, text: str | None) -> None:
    if not isinstance(vowels, list):
        errors.append(f"{label}: vowels не список")
        return
    for position, vowel in enumerate(vowels):
        item = f"{label}.vowels[{position}]"
        if not isinstance(vowel, dict):
            errors.append(f"{item}: не объект")
            continue
        if not isinstance(vowel.get("letter"), str):
            errors.append(f"{item}: letter не строка")
        _check_time_pair(errors, item, vowel.get("startMs"), vowel.get("endMs"))
        _check_time_pair(errors, item + ".phone", vowel.get("phoneStartMs"), vowel.get("phoneEndMs"))
        if vowel.get("verdict") not in ("PASS", "FAIL", "UNKNOWN"):
            errors.append(f"{item}: неверный verdict")
        if vowel.get("verdict") == "PASS" and vowel.get("phone") is None:
            errors.append(f"{item}: PASS без телефона")
        for field in ("phoneStressProbability", "letterStressProbability"):
            value = vowel.get(field)
            if value is not None and (not _is_number(value) or not 0.0 <= value <= 1.0):
                errors.append(f"{item}.{field}: должно быть в [0, 1]")
    if text is not None and vowels:
        expected = sum(1 for char in text if char in "аеёиоуыэюя")
        if len(vowels) != expected:
            errors.append(f"{label}: гласных {len(vowels)}, в тексте {expected}")


def _check_word(errors: list[str], position: int, word: Any) -> None:
    label = f"words[{position}]"
    if not isinstance(word, dict):
        errors.append(f"{label}: не объект")
        return
    if not isinstance(word.get("text"), str):
        errors.append(f"{label}: text не строка")
    _check_time_pair(errors, label, word.get("startMs"), word.get("endMs"))
    if word.get("spanSource") not in SPAN_SOURCES:
        errors.append(f"{label}: spanSource={word.get('spanSource')!r}")
    for field in ("pauseBeforeMs", "pauseAfterMs"):
        value = word.get(field)
        if value is not None and (not _is_number(value) or value < 0):
            errors.append(f"{label}.{field}: должно быть >= 0")
    _check_letters(errors, label, word.get("letters"), word.get("text") if word.get("spanSource") != "none" else None)
    _check_phones(errors, label, word.get("phones"))
    _check_vowels(errors, label, word.get("vowels"), word.get("text") if word.get("spanSource") != "none" else None)
    for silence_position, syllable in enumerate(word.get("syllables") or []):
        item = f"{label}.syllables[{silence_position}]"
        if not isinstance(syllable, dict):
            errors.append(f"{item}: не объект")
            continue
        _check_time_pair(errors, item, syllable.get("startMs"), syllable.get("endMs"), required=True)
        if not isinstance(syllable.get("vowel"), str):
            errors.append(f"{item}: vowel не строка")
    complete = word.get("syllablesComplete")
    if not isinstance(complete, bool):
        errors.append(f"{label}.syllablesComplete: не bool")
    match = word.get("match")
    if not isinstance(match, dict):
        errors.append(f"{label}.match: отсутствует")
    else:
        status = match.get("status")
        verdict = match.get("verdict")
        if status not in STATUSES:
            errors.append(f"{label}.match: status={status!r}")
        if verdict not in ("PASS", "FAIL", "UNKNOWN"):
            errors.append(f"{label}.match: verdict={verdict!r}")
        if status == "exact" and verdict != "PASS":
            errors.append(f"{label}.match: exact должен быть PASS")
        if status in ("substituted", "missing", "extra") and verdict != "FAIL":
            errors.append(f"{label}.match: {status} должен быть FAIL")
        if status in ("unsupported", "not_analyzed") and verdict != "UNKNOWN":
            errors.append(f"{label}.match: {status} должен быть UNKNOWN")
    stress = word.get("stress")
    if stress is not None:
        if not isinstance(stress, dict):
            errors.append(f"{label}.stress: не объект")
        else:
            if stress.get("status") not in STRESS_STATUSES:
                errors.append(f"{label}.stress: status={stress.get('status')!r}")
            if stress.get("verdict") not in ("PASS", "FAIL", "UNKNOWN"):
                errors.append(f"{label}.stress: verdict={stress.get('verdict')!r}")
            if stress.get("status") in ("pass", "fail") and stress.get("expected") is None:
                errors.append(f"{label}.stress: {stress.get('status')} без expected")
            if stress.get("basis") not in STRESS_BASES:
                errors.append(f"{label}.stress: basis={stress.get('basis')!r}")
            if stress.get("calibrated") is not False:
                errors.append(f"{label}.stress: calibrated должен быть false")
            for field in ("phoneDistribution", "letterDistribution"):
                values = stress.get(field)
                if values is not None:
                    if not isinstance(values, list):
                        errors.append(f"{label}.stress.{field}: не список")
                    elif any(not _is_number(value) or not 0.0 <= value <= 1.0 for value in values):
                        errors.append(f"{label}.stress.{field}: значения вне [0, 1]")
                    elif abs(sum(values) - 1.0) > 1e-4:
                        errors.append(f"{label}.stress.{field}: сумма {sum(values):.6f} != 1")
            for field in ("phoneTopProbability", "letterTopProbability"):
                value = stress.get(field)
                if value is not None and (not _is_number(value) or not 0.0 <= value <= 1.0):
                    errors.append(f"{label}.stress.{field}: должно быть в [0, 1]")
    sound = word.get("sound")
    if sound is not None:
        if not isinstance(sound, dict):
            errors.append(f"{label}.sound: не объект")
        else:
            if sound.get("vowelsVerdict") not in ("PASS", "FAIL", "UNKNOWN"):
                errors.append(f"{label}.sound: неверный vowelsVerdict")
            if sound.get("consonantsVerdict") not in ("PASS", "FAIL", "UNKNOWN"):
                errors.append(f"{label}.sound: неверный consonantsVerdict")
    phonetic = word.get("phonetic")
    if phonetic is not None:
        if not isinstance(phonetic, dict):
            errors.append(f"{label}.phonetic: не объект")
        else:
            if phonetic.get("verdict") not in ("PASS", "FAIL", "UNKNOWN"):
                errors.append(f"{label}.phonetic: неверный verdict")
            if phonetic.get("status") not in ("pass", "fail", "unknown", "not_scored"):
                errors.append(f"{label}.phonetic: status={phonetic.get('status')!r}")
            if not isinstance(phonetic.get("letters"), int) or phonetic.get("letters") < 0:
                errors.append(f"{label}.phonetic: letters должен быть >= 0")
            for field in ("score", "top1", "percent", "top1Percent"):
                value = phonetic.get(field)
                if value is not None and not _is_number(value):
                    errors.append(f"{label}.phonetic.{field}: не число")
            for field in ("score", "top1"):
                value = phonetic.get(field)
                if value is not None and not 0.0 <= value <= 1.0:
                    errors.append(f"{label}.phonetic.{field}: должно быть в [0, 1]")


def _check_summary(errors: list[str], data: dict[str, Any], words: list[dict[str, Any]], pauses: list[dict[str, Any]]) -> None:
    summary = data.get("summary")
    if not isinstance(summary, dict):
        errors.append("summary: отсутствует")
        return
    overall = summary.get("overall")
    if overall not in ("PASS", "FAIL", "UNKNOWN"):
        errors.append(f"summary: overall={overall!r}")
    counts = {
        "exact": 0, "substituted": 0, "missing": 0, "extra": 0,
        "boundary": 0, "unsupported": 0,
    }
    for word in words:
        match = word.get("match") if isinstance(word, dict) else None
        status = match.get("status") if isinstance(match, dict) else None
        if status in ("boundary_merged", "boundary_split", "boundary_rewrapped"):
            counts["boundary"] += 1
        elif status in counts:
            counts[status] += 1
    for key, count in counts.items():
        if summary.get(key) != count:
            errors.append(f"summary.{key}={summary.get(key)!r}, а в словах {count}")
    expected_words = sum(1 for word in words if isinstance(word, dict) and word.get("index") is not None)
    if summary.get("words") != expected_words:
        errors.append(f"summary.words={summary.get('words')!r}, а ожидаемых {expected_words}")
    vowel_fails = sum(
        1 for word in words
        if isinstance(word, dict) and isinstance(word.get("sound"), dict) and word["sound"].get("vowelsVerdict") == "FAIL"
    )
    if summary.get("vowelFails") != vowel_fails:
        errors.append(f"summary.vowelFails={summary.get('vowelFails')!r}, а в словах {vowel_fails}")
    stress_counts = {"pass": 0, "fail": 0, "unknown": 0}
    for word in words:
        stress = word.get("stress") if isinstance(word, dict) else None
        status = stress.get("status") if isinstance(stress, dict) else None
        if status in ("pass", "fail"):
            stress_counts[status] += 1
        elif status in ("unknown", "skipped_vowel"):
            stress_counts["unknown"] += 1
    for key, count in stress_counts.items():
        field = "stress" + key.capitalize()
        if summary.get(field) != count:
            errors.append(f"summary.{field}={summary.get(field)!r}, а в словах {count}")
    reasons = summary.get("reasons")
    if not isinstance(reasons, list):
        errors.append("summary.reasons: не список")
        reasons = []
    fail_rows = [
        word for word in words
        if isinstance(word, dict) and isinstance(word.get("match"), dict)
        and word["match"].get("verdict") == "FAIL"
    ]
    sound_fails = [
        word for word in words
        if isinstance(word, dict) and isinstance(word.get("sound"), dict)
        and word["sound"].get("vowelsVerdict") == "FAIL"
    ]
    stress_fails = [
        word for word in words
        if isinstance(word, dict) and isinstance(word.get("stress"), dict)
        and word["stress"].get("status") == "fail"
    ]
    stress_unknown = [
        word for word in words
        if isinstance(word, dict) and isinstance(word.get("stress"), dict)
        and word["stress"].get("status") in ("unknown", "skipped_vowel")
    ]
    unsupported = [
        word for word in words
        if isinstance(word, dict) and isinstance(word.get("match"), dict)
        and word["match"].get("status") == "unsupported"
    ]
    if overall == "PASS":
        if fail_rows or sound_fails or stress_fails or stress_unknown or unsupported:
            errors.append("summary: PASS при FAIL/UNKNOWN в словах")
        if summary.get("vowelFails"):
            errors.append("summary: PASS при vowelFails > 0")
    elif overall == "FAIL":
        if not (fail_rows or sound_fails or stress_fails):
            errors.append("summary: FAIL без ни одного FAIL-слова/звука/ударения")
    elif overall == "UNKNOWN":
        if fail_rows or sound_fails or stress_fails:
            errors.append("summary: UNKNOWN при наличии FAIL")
        if not reasons:
            errors.append("summary: UNKNOWN без причин")
    if overall != "PASS" and not reasons:
        errors.append("summary: не-PASS без причин")
    verdicts = summary.get("verdicts")
    if verdicts is not None:
        if not isinstance(verdicts, dict):
            errors.append("summary.verdicts: не объект")
        else:
            for field in ("text", "phonetic", "stress", "combined"):
                if verdicts.get(field) not in ("PASS", "FAIL", "UNKNOWN"):
                    errors.append(f"summary.verdicts.{field}={verdicts.get(field)!r}")
            if verdicts.get("text") != overall:
                errors.append("summary.verdicts.text != summary.overall")
            values = [verdicts.get("phonetic"), verdicts.get("stress")]
            expected_combined = "FAIL" if "FAIL" in values else ("UNKNOWN" if "UNKNOWN" in values else "PASS")
            if verdicts.get("combined") != expected_combined:
                errors.append("summary.verdicts.combined не согласован с phonetic/stress")
    phonetic = summary.get("phonetic")
    if phonetic is not None:
        if not isinstance(phonetic, dict):
            errors.append("summary.phonetic: не объект")
        else:
            if phonetic.get("verdict") not in ("PASS", "FAIL", "UNKNOWN"):
                errors.append("summary.phonetic: неверный verdict")
            for field in ("score", "top1"):
                value = phonetic.get(field)
                if value is not None and (not _is_number(value) or not 0.0 <= value <= 1.0):
                    errors.append(f"summary.phonetic.{field}: должно быть в [0, 1]")
            for field in ("words", "pass", "fail", "unknown", "letters"):
                value = phonetic.get(field)
                if not isinstance(value, int) or value < 0:
                    errors.append(f"summary.phonetic.{field}: должен быть >= 0")
            if all(isinstance(phonetic.get(field), int) for field in ("words", "pass", "fail", "unknown")):
                if phonetic["pass"] + phonetic["fail"] + phonetic["unknown"] != phonetic["words"]:
                    errors.append("summary.phonetic: pass+fail+unknown != words")
    stress_summary = summary.get("stress")
    if stress_summary is not None:
        if not isinstance(stress_summary, dict):
            errors.append("summary.stress: не объект")
        else:
            if stress_summary.get("verdict") not in ("PASS", "FAIL", "UNKNOWN"):
                errors.append("summary.stress: неверный verdict")
            ints = {field: stress_summary.get(field) for field in ("eligible", "decided", "correct", "wrong", "unknown")}
            for field, value in ints.items():
                if not isinstance(value, int) or value < 0:
                    errors.append(f"summary.stress.{field}: должен быть >= 0")
            if all(isinstance(value, int) for value in ints.values()):
                if ints["decided"] != ints["correct"] + ints["wrong"]:
                    errors.append("summary.stress: decided != correct+wrong")
                if ints["eligible"] != ints["decided"] + ints["unknown"]:
                    errors.append("summary.stress: eligible != decided+unknown")
            for field in ("accuracyPercent", "coveragePercent"):
                value = stress_summary.get(field)
                if value is not None and (not _is_number(value) or not 0.0 <= value <= 100.0):
                    errors.append(f"summary.stress.{field}: должно быть в [0, 100]")
    for position, pause in enumerate(pauses):
        if not isinstance(pause, dict):
            errors.append(f"pauses[{position}]: не объект")
            continue
        _check_time_pair(errors, f"pauses[{position}]", pause.get("startMs"), pause.get("endMs"), required=True)
        duration = pause.get("durationMs")
        if not _is_number(duration) or duration < 0:
            errors.append(f"pauses[{position}].durationMs: не число >= 0")
        for field in ("wordBefore", "wordAfter"):
            value = pause.get(field)
            if value is not None and not isinstance(value, int):
                errors.append(f"pauses[{position}].{field}: не int")


def validate_report(data: dict[str, Any]) -> list[str]:
    """Проверить инварианты JSON-отчёта; пустой список — отчёт согласован."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["отчёт не объект"]
    if data.get("schemaVersion") != "audio-qa/1":
        errors.append(f"schemaVersion={data.get('schemaVersion')!r}")
    for field in ("model", "audio", "text", "timing"):
        if not isinstance(data.get(field), dict):
            errors.append(f"{field}: не объект")
    words = data.get("words")
    if not isinstance(words, list):
        errors.append("words: не список")
        words = []
    seen: set[int] = set()
    previous_start: float | None = None
    for position, word in enumerate(words):
        _check_word(errors, position, word)
        if not isinstance(word, dict):
            continue
        index = word.get("index")
        if index is not None:
            if not isinstance(index, int):
                errors.append(f"words[{position}].index: не int")
            elif index in seen:
                errors.append(f"words[{position}].index: дубликат {index}")
            else:
                seen.add(index)
        start = word.get("startMs")
        if _is_number(start):
            if previous_start is not None and start < previous_start:
                errors.append(f"words[{position}]: startMs не монотонен")
            previous_start = float(start)
    pauses = data.get("pauses")
    if not isinstance(pauses, list):
        errors.append("pauses: не список")
        pauses = []
    _check_summary(errors, data, words, pauses)
    audio = data.get("audio")
    if isinstance(audio, dict):
        duration = audio.get("durationMs")
        if not _is_number(duration) or duration < 0:
            errors.append("audio.durationMs: не число >= 0")
        rate = audio.get("sampleRate")
        if not isinstance(rate, int) or rate <= 0:
            errors.append("audio.sampleRate: не положительный int")
    text = data.get("text")
    if isinstance(text, dict):
        if not isinstance(text.get("words"), int):
            errors.append("text.words: не int")
    return errors
