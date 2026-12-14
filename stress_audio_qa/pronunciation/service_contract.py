"""Сервисный контракт ``audio-qa-service/1`` поверх фасада произношения.

На входе base64-аудио и реплики, на выходе ``words`` с привязкой к репликам,
``mapping`` и отчёт по слову. Компактная модель проверяет ударение и даёт
таймкоды слов, но не считает фонетику и гласные — эти поля не выдумываются.

Функции чистые: модель и аудио не трогаются, кроме :func:`analyze_segments`,
которая получает уже загруженный ``PronunciationQa``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from stress_audio_qa.text_stress import ACUTE, GRAVE, LETTERS, PLUS

TAG = re.compile(r"<[^<>]*>")
BRACKET = re.compile(r"\[[^\]]*\]")
BRACE = re.compile(r"\{[^\}]*\}")

SERVICE_SCHEMA = "audio-qa-service/1"


@dataclass(frozen=True)
class SegmentToken:
    """Слово реплики: нормализованные буквы и полуоткрытые смещения."""

    text: str
    start: int
    end: int


def _masked(text: str, strip_brackets: bool = True) -> str:
    """Заменить служебные метки пробелами, сохранив длину и позиции слов."""
    chars = list(text)

    def mask(match: re.Match[str]) -> None:
        for index in range(match.start(), match.end()):
            chars[index] = " "

    for match in TAG.finditer(text):
        mask(match)
    current = "".join(chars)
    patterns = (BRACKET, BRACE) if strip_brackets else (BRACE,)
    for pattern in patterns:
        for match in pattern.finditer(current):
            for index in range(match.start(), match.end()):
                chars[index] = " "
        current = "".join(chars)
    return current


def segment_tokens(text: str, strip_brackets: bool = True) -> list[SegmentToken]:
    """Слова реплики теми же правилами, что ``parse_text`` (дефис — граница)."""
    masked = _masked(text, strip_brackets)
    result: list[SegmentToken] = []
    kind: str | None = None
    start = 0
    end = 0
    letters: list[str] = []

    def flush() -> None:
        nonlocal kind, letters
        if kind and letters:
            result.append(SegmentToken("".join(letters), start, end))
        kind = None
        letters = []

    for index, char in enumerate(masked):
        if char in (PLUS, ACUTE, GRAVE):
            continue
        low = char.lower()
        if low in LETTERS:
            if kind != "cyr":
                flush()
                kind = "cyr"
                start = index
            letters.append(low)
            end = index + 1
        elif char.isalnum():
            if kind != "foreign":
                flush()
                kind = "foreign"
                start = index
            letters.append(low)
            end = index + 1
        else:
            flush()
    flush()
    return result


def _report_words(report: dict[str, Any]) -> list[dict[str, Any]]:
    words = [
        word for word in report.get("words") or []
        if isinstance(word, dict) and isinstance(word.get("index"), int)
    ]
    words.sort(key=lambda word: word["index"])
    return words


def _span(word: dict[str, Any]) -> tuple[float, float] | None:
    start = word.get("startMs")
    end = word.get("endMs")
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return None
    if end <= start:
        return None
    return float(start), float(end)


def interpolate_spans(
    spans: Sequence[tuple[float, float] | None],
    duration: float,
) -> list[tuple[float, float]]:
    """Заполнить пропуски пропорционально и сделать интервалы валидными."""
    count = len(spans)
    if not count:
        return []
    if duration <= 0:
        return [(float(index), float(index + 1)) for index in range(count)]
    result: list[tuple[float, float] | None] = list(spans)
    index = 0
    while index < count:
        if result[index] is not None:
            index += 1
            continue
        run_start = index
        while index < count and result[index] is None:
            index += 1
        run_end = index - 1
        left = result[run_start - 1][1] if run_start > 0 and result[run_start - 1] else 0.0
        right = result[index][0] if index < count and result[index] else duration
        if right < left:
            right = left
        length = run_end - run_start + 1
        step = (right - left) / length
        for offset in range(length):
            result[run_start + offset] = (left + step * offset, left + step * (offset + 1))
    fixed: list[tuple[float, float]] = []
    previous_end = 0.0
    for position, span in enumerate(result):
        assert span is not None
        start = min(max(0.0, span[0]), duration)
        end = min(duration, max(span[1], start + 1.0))
        if position and start < previous_end:
            start = previous_end
            end = max(end, start + 1.0)
        if end > duration or end <= start:
            # Слов больше, чем миллисекунд: честно отказываемся от таймкодов.
            return []
        fixed.append((round(start, 1), round(end, 1)))
        previous_end = end
    return fixed


def map_segments(
    report: dict[str, Any],
    segments: Iterable[dict[str, Any]],
    *,
    strip_brackets: bool = True,
) -> dict[str, Any]:
    """Разложить ожидаемые слова отчёта по репликам и смещениям текста."""
    expected = _report_words(report)
    duration = float((report.get("audio") or {}).get("durationMs") or 0.0)
    items = [
        item for item in segments
        if isinstance(item, dict) and isinstance(item.get("id"), str)
        and isinstance(item.get("text"), str)
    ]
    tokens_by_segment: list[list[SegmentToken]] = []
    total = 0
    for item in items:
        tokens = segment_tokens(item["text"], strip_brackets)
        tokens_by_segment.append(tokens)
        total += len(tokens)

    mapping_ok = 0 < total == len(expected)
    spans: list[tuple[float, float] | None] = [_span(word) for word in expected]
    fixed = interpolate_spans(spans, duration) if mapping_ok else []
    words: list[dict[str, Any]] = []
    utterances: dict[str, Any] = {}
    cursor = 0
    for item, tokens in zip(items, tokens_by_segment):
        start_index = cursor
        mapped: list[dict[str, Any]] = []
        for offset, token in enumerate(tokens):
            if not mapping_ok or cursor >= len(expected):
                break
            word = expected[cursor]
            span = fixed[cursor] if cursor < len(fixed) else (0.0, 0.0)
            same = token.text == str(word.get("text") or "")
            mapped.append({
                "index": cursor,
                "word": str(word.get("text") or ""),
                "startMs": span[0],
                "endMs": span[1],
                "utteranceId": item["id"],
                "indexInUtterance": offset,
                "charStart": token.start if same else None,
                "charEnd": token.end if same else None,
            })
            cursor += 1
        if mapped:
            utterances[item["id"]] = {
                "firstWord": start_index,
                "lastWord": cursor - 1,
                "startMs": mapped[0]["startMs"],
                "endMs": mapped[-1]["endMs"],
                "words": len(mapped),
                "coverage": 1.0,
            }
        else:
            utterances[item["id"]] = None
        words.extend(mapped)
    return {
        "words": words,
        "utterances": utterances,
        "mappingOk": mapping_ok,
        "expectedWords": len(expected),
        "tokens": total,
    }


_MATCH_STATUS = {
    "ok": "exact",
    "partial": "substituted",
    "missing": "missing",
    "out_of_order": "missing",
}


def _stress_verdict(word: dict[str, Any]) -> tuple[str, str]:
    correct = word.get("stressCorrect")
    if correct is True:
        return "PASS", "pass"
    if correct is False and word.get("stressSeverity") == "error":
        return "FAIL", "fail"
    return "UNKNOWN", "unknown"


def build_service_report(report: dict[str, Any]) -> dict[str, Any]:
    """Оставить только то, что компактная модель действительно проверила."""
    words = []
    for word in _report_words(report):
        verdict, status = _stress_verdict(word)
        words.append({
            "index": word["index"],
            "text": word.get("text"),
            "startMs": word.get("startMs"),
            "endMs": word.get("endMs"),
            "match": {
                "status": _MATCH_STATUS.get(str(word.get("status")), "unsupported"),
                "recognized": None,
            },
            "stress": {
                "expected": word.get("stressExpectedVowel"),
                "phone": word.get("stressObservedVowel"),
                "letter": None,
                "confidence": word.get("stressScore"),
                "verdict": verdict,
                "status": status,
                "basis": "mobile_stress_head",
                "calibrated": False,
            },
        })
    return {
        "schemaVersion": "pronunciation-qa/1",
        "model": report.get("model"),
        "words": words,
    }


def analyze_segments(
    qa,
    audio: str | Path,
    segments: Iterable[dict[str, Any]],
    *,
    strip_brackets: bool = True,
) -> dict[str, Any]:
    """Один анализ аудио по склейке реплик; вернуть сервисный конверт."""
    items = [
        item for item in segments
        if isinstance(item, dict) and isinstance(item.get("id"), str)
        and isinstance(item.get("text"), str)
    ]
    texts = []
    for item in items:
        spoken = item.get("spokenText")
        texts.append(spoken if isinstance(spoken, str) and spoken else item["text"])
    combined = "\n".join(texts)

    started = time.perf_counter()
    analysis = qa.analyze_file(audio, combined)
    analyze_ms = (time.perf_counter() - started) * 1000.0
    report = analysis.report
    mapping = map_segments(report, items, strip_brackets=strip_brackets)
    duration = (report.get("audio") or {}).get("durationMs")
    duration_ms = float(duration) if isinstance(duration, (int, float)) else None

    mapped_segments = []
    for item in items:
        value = mapping["utterances"].get(item["id"])
        if isinstance(value, dict):
            mapped_segments.append({"id": item["id"], **value})

    return {
        "ok": True,
        "schema": SERVICE_SCHEMA,
        "model": report.get("model") or {},
        "durationMs": duration_ms,
        "analyzeMs": round(analyze_ms, 1),
        "decodeMs": round(analysis.timings.decode_ms, 1),
        "segments": mapped_segments,
        "words": mapping["words"],
        "mapping": {
            "ok": mapping["mappingOk"],
            "expectedWords": mapping["expectedWords"],
            "tokens": mapping["tokens"],
        },
        "report": build_service_report(report),
    }
