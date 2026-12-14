"""Схема ``pronunciation-qa/1``: сборка отчёта и self-check инвариантов.

Отчёт — надмножество ``mobile.assessment`` в camelCase, как ``audio-qa/1``:
к нему добавлены модель/аудио/текст, тайминги, свободные фонемы с таймкодами,
агрегат по ударению и предупреждения. Вердикт фасада строже mobile: ошибка
ударения и найденные пропуски не маскируются OOV-словом — ``UNKNOWN`` остаётся
только там, где действительно нечего проверять.

Валидатор проверяет структуру, а не восстанавливает вердикт «по числам»:
монотонность времени, ссылки issues, счётчики и то, что ``ok`` не прячет
``issues``/``error``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from stress_audio_qa.mobile.assessment import OOV_COVERAGE_FLOOR, ExpectedPhone, ExpectedWord
from stress_audio_qa.pronunciation.text import vowel_ordinal

SCHEMA_VERSION = "pronunciation-qa/1"
STATUSES = {"ok", "issues", "unknown"}
WORD_STATUSES = {"ok", "partial", "missing", "out_of_order", "unknown"}
PHONE_STATUSES = {"ok", "near", "substitution", "missing"}
SEVERITIES = {"error", "warning"}


def _round(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _status(value: Any) -> str:
    text = str(value or "").lower()
    if text in STATUSES:
        return text
    raise ValueError(f"Неизвестный статус вердикта: {value!r}")


def _counts(mobile: dict[str, Any]) -> dict[str, int]:
    raw = mobile.get("counts") or {}
    words = mobile.get("words") or []

    def value(name: str) -> int:
        return int(raw.get(name, 0) or 0)

    return {
        "expectedPhones": value("expected_phones"),
        "matchedPhones": value("matched_phones"),
        "skippedPhones": value("skipped_phones"),
        "expectedWords": value("expected_words"),
        "missingWords": value("missing_words"),
        "partialWords": value("partial_words"),
        "partialWordsError": value("partial_words_error"),
        "outOfOrderWords": value("out_of_order_words"),
        "substitutions": value("substitutions"),
        "substitutionsError": value("substitutions_error"),
        "substitutionsWarning": value("substitutions_warning"),
        "nearMisses": value("near_misses"),
        "extraRuns": value("extra_runs"),
        "extraRunsError": value("extra_runs_error"),
        "g2pWords": value("g2p_words"),
        "stressEvaluated": sum(1 for row in words if row.get("stress_correct") is not None),
        "stressMismatches": sum(1 for row in words if row.get("stress_correct") is False),
        "stressMismatchesError": sum(1 for row in words if row.get("stress_severity") == "error"),
    }


def _verdict(mobile: dict[str, Any], counts: dict[str, int], unknown_words: Sequence[int]) -> dict[str, Any]:
    has_alignment = bool(mobile.get("phones"))
    if not has_alignment:
        pronunciation = "unknown"
    else:
        # Одиночная внутриклассовая замена — предупреждение, а не вердикт:
        # на чистой речи таких замен 3,7 % телефонов, и запись из 20–50
        # телефонов почти всегда содержала бы одну. Вердикт ISSUES требует
        # ошибки уровня слова (переход класс↔класс или две замены в слове).
        pronunciation = "issues" if counts["substitutionsError"] else "ok"

    completeness_errors = (
        counts["missingWords"] + counts["partialWordsError"]
        + counts["outOfOrderWords"] + counts["extraRunsError"]
    )
    coverage = mobile.get("coverage")
    if not has_alignment and not mobile.get("words"):
        completeness = "unknown"
    elif completeness_errors:
        completeness = "issues"
    elif not counts["expectedPhones"]:
        completeness = "unknown"
    elif unknown_words and (
        coverage is None or float(coverage) < OOV_COVERAGE_FLOOR
    ):
        # Один OOV в длинной реплике не отменяет проверку остальных слов:
        # unknown_word остаётся предупреждением, покрытие видно в text.coverage.
        completeness = "unknown"
    else:
        completeness = "ok"

    words = mobile.get("words") or []
    if counts["stressMismatchesError"]:
        stress = "issues"
    elif counts["stressEvaluated"]:
        # Одно слово без оценки (пропуск/частичное совпадение) не делает
        # неопределённой проверку ударения всей реплики: в words[] у него
        # stressCorrect=null, а вердикт строится по проверенным словам.
        stress = "ok"
    else:
        stress = "unknown"

    values = (pronunciation, completeness, stress)
    if "issues" in values:
        status = "issues"
    elif "unknown" in values:
        status = "unknown"
    else:
        status = "ok"

    if status == "issues":
        if completeness == "issues":
            reason = "completeness_issues"
        elif pronunciation == "issues":
            reason = "pronunciation_issues"
        else:
            reason = "stress_mismatch"
    elif status == "unknown":
        reason = str(mobile.get("reason") or "unknown")
        if reason == "aligned":
            reason = "stress_unknown" if not unknown_words else "unknown_words"
    else:
        reason = "aligned"

    return {
        "status": status,
        "pronunciation": pronunciation,
        "completeness": completeness,
        "stress": stress,
        "calibrated": False,
        "reason": reason,
    }


def _phone_rows(mobile: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in mobile.get("phones") or []:
        rows.append({
            "index": int(row["index"]),
            "token": row.get("token"),
            "expected": row.get("token"),
            "observed": row.get("observed"),
            "observedId": row.get("observed_id"),
            "startMs": _round(row.get("start_ms"), 1),
            "endMs": _round(row.get("end_ms"), 1),
            "frames": int(row.get("frames", 0)),
            "posterior": _round(row.get("posterior")),
            "observedPosterior": _round(row.get("observed_posterior")),
            "blankPosterior": _round(row.get("blank_posterior")),
            "gopRaw": _round(row.get("gop_raw")),
            "entropy": _round(row.get("entropy")),
            "margin": _round(row.get("margin")),
            "stress": row.get("stress"),
            "word": int(row.get("word", 0)),
            "expectedStress": int(row.get("expected_stress", -1)),
            "wordFinal": bool(row.get("word_final", False)),
            "status": row.get("status", "missing"),
            "reason": row.get("reason"),
            "cost": _round(row.get("cost")),
        })
    return rows


def _word_rows(
    mobile: dict[str, Any],
    phones: Sequence[ExpectedPhone],
    words: Sequence[ExpectedWord],
    stressed: Sequence[str | None],
) -> list[dict[str, Any]]:
    rows = []
    for row in mobile.get("words") or []:
        index = int(row["index"])
        word = words[index] if 0 <= index < len(words) else None
        expected_local = row.get("stress_expected")
        observed_local = row.get("stress_observed")
        expected_vowel = vowel_ordinal(phones, word, expected_local) if word is not None else None
        observed_vowel = vowel_ordinal(phones, word, observed_local) if word is not None else None
        rows.append({
            "index": index,
            "text": row.get("text"),
            "stressed": stressed[index] if 0 <= index < len(stressed) else None,
            "status": row.get("status"),
            "source": word.source if word is not None else None,
            "startMs": _round(row.get("start_ms"), 1),
            "endMs": _round(row.get("end_ms"), 1),
            "estimated": bool(row.get("estimated", False)),
            "coverage": _round(row.get("coverage")),
            "matchedPhones": int(row.get("matched", 0)),
            "expectedPhones": int(row.get("expected", 0)),
            "stressExpectedVowel": expected_vowel,
            "stressObservedVowel": observed_vowel,
            "stressCorrect": row.get("stress_correct"),
            "stressScore": _round(row.get("stress_score")),
            "stressExplicit": bool(row.get("stress_explicit", False)),
            "stressSeverity": row.get("stress_severity"),
            "phones": list(row.get("phones") or []),
        })
    return rows


def _issues(mobile: dict[str, Any], phone_rows: Sequence[dict[str, Any]], word_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for issue in mobile.get("issues") or []:
        indices = [int(index) for index in issue.get("phones") or []]
        selected = [phone_rows[index] for index in indices if 0 <= index < len(phone_rows)]
        starts = [row["startMs"] for row in selected if row["startMs"] is not None]
        ends = [row["endMs"] for row in selected if row["endMs"] is not None]
        issue_start = _round(issue.get("start_ms"), 1)
        issue_end = _round(issue.get("end_ms"), 1)
        if issue_start is not None and issue_end is not None:
            starts = [issue_start]
            ends = [issue_end]
        word_index = issue.get("word")
        if (not starts or not ends) and isinstance(word_index, int) and 0 <= word_index < len(word_rows):
            word = word_rows[word_index]
            starts = [word["startMs"]] if word["startMs"] is not None else []
            ends = [word["endMs"]] if word["endMs"] is not None else []
        result.append({
            "type": issue.get("type"),
            "word": word_index,
            "text": issue.get("text"),
            "source": issue.get("source"),
            "phones": indices,
            "expected": list(issue.get("expected") or []),
            "observed": list(issue.get("observed") or []),
            "severity": issue.get("severity"),
            "reason": issue.get("reason"),
            "startMs": min(starts) if starts else None,
            "endMs": max(ends) if ends else None,
        })
    return result


def _free_phones(free_segments: Sequence[Any], id_to_token: dict[int, str], frame_ms: float) -> list[dict[str, Any]]:
    return [
        {
            "token": id_to_token.get(int(segment.token_id), f"[ID:{int(segment.token_id)}]"),
            "startMs": _round(segment.start * frame_ms, 1),
            "endMs": _round(segment.end * frame_ms, 1),
        }
        for segment in free_segments
    ]


def build_report(
    *,
    mobile: dict[str, Any],
    model: dict[str, Any],
    audio: dict[str, Any],
    text: dict[str, Any],
    expected_phones: Sequence[ExpectedPhone],
    expected_words: Sequence[ExpectedWord],
    stressed_words: Sequence[str | None],
    free_segments: Sequence[Any],
    id_to_token: dict[int, str],
    frame_ms: float,
    performance: dict[str, float | None],
    warnings: Sequence[str],
    streaming: dict[str, Any] | None = None,
    item_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Собрать отчёт ``pronunciation-qa/1`` из mobile-отчёта и метаданных."""
    counts = _counts(mobile)
    unknown_words = [int(index) for index in mobile.get("unknown_words") or []]
    phones = _phone_rows(mobile)
    words = _word_rows(mobile, expected_phones, expected_words, stressed_words)
    issues = _issues(mobile, phones, words)
    duration = audio.get("durationMs")
    total = performance.get("totalMs")
    rtf = None
    if duration and total is not None and duration > 0:
        rtf = round(float(total) / float(duration), 6)
    timecodes = mobile.get("timecodes") or {}
    return {
        "schemaVersion": SCHEMA_VERSION,
        "id": item_id,
        "model": {
            **model,
            "frameMs": float(frame_ms),
            "calibrated": False,
        },
        "audio": audio,
        "text": text,
        "verdict": _verdict(mobile, counts, unknown_words),
        "counts": counts,
        "timecodes": {
            "phones": [
                {"index": int(row["index"]), "startMs": _round(row.get("start_ms"), 1), "endMs": _round(row.get("end_ms"), 1)}
                for row in timecodes.get("phones") or []
            ],
            "words": [
                {
                    "index": int(row["index"]),
                    "text": row.get("text"),
                    "startMs": _round(row.get("start_ms"), 1),
                    "endMs": _round(row.get("end_ms"), 1),
                    "estimated": bool(row.get("estimated", False)),
                }
                for row in timecodes.get("words") or []
            ],
        },
        "words": words,
        "phones": phones,
        "freePhones": _free_phones(free_segments, id_to_token, frame_ms),
        "issues": issues,
        "performance": {
            "decodeMs": _round(performance.get("decodeMs"), 1),
            "melMs": _round(performance.get("melMs"), 1),
            "modelMs": _round(performance.get("modelMs"), 1),
            "postMs": _round(performance.get("postMs"), 1),
            "totalMs": _round(performance.get("totalMs"), 1),
            "rtf": rtf,
        },
        "warnings": list(warnings),
        "streaming": streaming,
        "meta": meta,
    }


def dumps(report: dict[str, Any]) -> str:
    """JSON отчёта: без NaN/Infinity, с юникодом и отступами."""
    return json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)


def write(path: str | Path, report: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(report) + "\n", encoding="utf-8")
    return target


def validate_report(data: dict[str, Any]) -> list[str]:
    """Проверить структуру отчёта; вернуть список ошибок (пусто — валиден)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["отчёт должен быть объектом"]
    if data.get("schemaVersion") != SCHEMA_VERSION:
        return [f"schemaVersion={data.get('schemaVersion')!r}, ожидается {SCHEMA_VERSION!r}"]

    required = ("model", "audio", "text", "verdict", "counts", "timecodes", "words", "phones", "freePhones", "issues", "performance", "warnings")
    for key in required:
        if key not in data:
            errors.append(f"нет поля {key}")
    if errors:
        return errors

    try:
        json.dumps(data, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        errors.append(f"JSON-сериализация: {error}")

    model = data["model"]
    verdict = data["verdict"]
    counts = data["counts"]
    words = data["words"]
    phones = data["phones"]
    issues = data["issues"]

    if model.get("calibrated") is not False or verdict.get("calibrated") is not False:
        errors.append("calibrated должен быть false: L2-калибровки нет")
    if not isinstance(model.get("frameMs"), (int, float)) or model.get("frameMs") <= 0:
        errors.append("model.frameMs должен быть положительным")

    if verdict.get("status") not in STATUSES:
        errors.append(f"verdict.status={verdict.get('status')!r}")
    for key in ("pronunciation", "completeness", "stress"):
        if verdict.get(key) not in STATUSES:
            errors.append(f"verdict.{key}={verdict.get(key)!r}")
    values = [verdict.get("pronunciation"), verdict.get("completeness"), verdict.get("stress")]
    expected = "issues" if "issues" in values else ("unknown" if "unknown" in values else "ok")
    if verdict.get("status") != expected:
        errors.append(f"verdict.status={verdict.get('status')!r}, по компонентам {expected!r}")

    if len(phones) > counts.get("expectedPhones", 0):
        errors.append("телефонов больше, чем expectedPhones")
    if len(words) > counts.get("expectedWords", 0):
        errors.append("слов больше, чем expectedWords")
    if verdict.get("status") != "unknown":
        if len(phones) != counts.get("expectedPhones", 0):
            errors.append("число телефонов не совпадает с expectedPhones")
        if len(words) != counts.get("expectedWords", 0):
            errors.append("число слов не совпадает с expectedWords")

    previous = -1
    for row in phones:
        index = row.get("index")
        if not isinstance(index, int) or index <= previous:
            errors.append(f"phones: индекс {index!r} не по порядку")
            break
        previous = index
        if row.get("status") not in PHONE_STATUSES:
            errors.append(f"phones[{index}].status={row.get('status')!r}")
        start, end = row.get("startMs"), row.get("endMs")
        if row.get("status") == "missing":
            if start is not None or end is not None:
                errors.append(f"phones[{index}]: у missing не должно быть времени")
        elif start is None or end is None or start > end:
            errors.append(f"phones[{index}]: некорректное время {start!r}..{end!r}")

    previous = -1
    for row in words:
        index = row.get("index")
        if not isinstance(index, int) or index <= previous:
            errors.append(f"words: индекс {index!r} не по порядку")
            break
        previous = index
        if row.get("status") not in WORD_STATUSES:
            errors.append(f"words[{index}].status={row.get('status')!r}")
        start, end = row.get("startMs"), row.get("endMs")
        if start is None or end is None or start > end:
            errors.append(f"words[{index}]: некорректное время {start!r}..{end!r}")
        correct = row.get("stressCorrect")
        expected_vowel = row.get("stressExpectedVowel")
        observed_vowel = row.get("stressObservedVowel")
        if correct is not None and (expected_vowel is None or observed_vowel is None):
            errors.append(f"words[{index}]: stressCorrect без позиций ударения")
        if correct is not None and not isinstance(correct, bool):
            errors.append(f"words[{index}].stressCorrect={correct!r}")

    matched = sum(1 for row in phones if row.get("status") != "missing")
    if matched != counts.get("matchedPhones", 0):
        errors.append(f"matchedPhones={counts.get('matchedPhones')}, фактически {matched}")
    if len(data["timecodes"].get("phones") or []) != matched:
        errors.append("timecodes.phones не совпадает с числом найденных телефонов")
    if len(data["timecodes"].get("words") or []) != len(words):
        errors.append("timecodes.words не совпадает с числом слов")
    if counts.get("substitutions", 0) != sum(1 for row in phones if row.get("status") == "substitution"):
        errors.append("counts.substitutions не совпадает с телефонами")
    if counts.get("stressMismatches", 0) != sum(1 for row in words if row.get("stressCorrect") is False):
        errors.append("counts.stressMismatches не совпадает со словами")
    if counts.get("stressEvaluated", 0) != sum(1 for row in words if row.get("stressCorrect") is not None):
        errors.append("counts.stressEvaluated не совпадает со словами")
    g2p_words = data.get("text", {}).get("g2pWords") or []
    if counts.get("g2pWords", 0) != len(g2p_words):
        errors.append("counts.g2pWords не совпадает с text.g2pWords")
    if any(row.get("source") not in (None, "lexicon", "g2p") for row in words):
        errors.append("words.source вне lexicon/g2p")

    if verdict.get("pronunciation") == "issues" and counts.get("substitutionsError", 0) == 0:
        errors.append("pronunciation=issues без ошибок-замен")
    if verdict.get("pronunciation") == "ok" and counts.get("substitutionsError", 0):
        errors.append("pronunciation=ok при ошибках-заменах")
    if counts.get("substitutions", 0) != counts.get("substitutionsError", 0) + counts.get("substitutionsWarning", 0):
        errors.append("counts.substitutions != error + warning")
    completeness_errors = (
        counts.get("missingWords", 0) + counts.get("partialWordsError", 0)
        + counts.get("outOfOrderWords", 0) + counts.get("extraRunsError", 0)
    )
    if verdict.get("completeness") == "issues" and not completeness_errors:
        errors.append("completeness=issues без ошибок полноты")
    if verdict.get("completeness") == "ok" and completeness_errors:
        errors.append("completeness=ok при ошибках полноты")
    if verdict.get("stress") == "issues" and not counts.get("stressMismatchesError", 0):
        errors.append("stress=issues без гейтящих расхождений ударения")
    if verdict.get("stress") == "ok" and counts.get("stressMismatchesError", 0):
        errors.append("stress=ok при гейтящих расхождениях ударения")

    free = data["freePhones"]
    previous_end = -1.0
    for row in free:
        start, end = row.get("startMs"), row.get("endMs")
        if not row.get("token") or start is None or end is None or start > end:
            errors.append(f"freePhones: некорректная запись {row!r}")
            break
        if start < previous_end:
            errors.append("freePhones: перекрытие/непорядок времени")
            break
        previous_end = end

    for issue in issues:
        if issue.get("type") is None or issue.get("severity") not in SEVERITIES:
            errors.append(f"issues: некорректная запись {issue!r}")
            continue
        if any(not 0 <= int(index) < len(phones) for index in issue.get("phones") or []):
            errors.append(f"issues[{issue.get('type')}]: ссылка на несуществующий телефон")
        if issue.get("startMs") is None or issue.get("endMs") is None:
            errors.append(f"issues[{issue.get('type')}]: нет локализации по времени")

    if verdict.get("status") == "ok":
        if any(issue.get("severity") == "error" for issue in issues):
            errors.append("status=ok при наличии error-issues")
        if counts.get("stressMismatchesError", 0):
            errors.append("status=ok при гейтящем расхождении ударения")

    performance = data["performance"]
    for key in ("decodeMs", "melMs", "modelMs", "postMs", "totalMs"):
        value = performance.get(key)
        if value is not None and (not isinstance(value, (int, float)) or value < 0):
            errors.append(f"performance.{key}={value!r}")
    if performance.get("rtf") is not None and performance["rtf"] < 0:
        errors.append("performance.rtf отрицательный")

    coverage = data["text"].get("coverage")
    if coverage is not None and not 0 <= coverage <= 1:
        errors.append(f"text.coverage={coverage!r} вне [0, 1]")

    return errors
