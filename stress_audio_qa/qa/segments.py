"""Реплики в одном аудио: слова QA → таймкоды и смещения в исходном тексте.

QA-движок разбирает весь файл как один текст. Для нарезки по репликам нужны
границы реплик, а подсветка в исходном тексте — смещения слов в исходной строке
(с тегами и ударениями). Модуль режет ожидаемый текст на те же слова, что
:func:`stress_audio_qa.qa.text.expected_words`, сохраняя позиции символов,
и раскладывает слова отчёта по репликам в порядке чтения.

Таймкоды берутся из отчёта (при ``prefer_forced_spans=True`` — из
принудительного Viterbi). Пропуски/нулевые спаны интерполируются внутри
сегмента: нарезка требует монотонных интервалов ``end > start``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from stress_audio_qa.text_stress import ACUTE, GRAVE, LETTERS, PLUS

TAG = re.compile(r"<[^<>]*>")
BRACKET = re.compile(r"\[[^\]]*\]")
BRACE = re.compile(r"\{[^\}]*\}")


@dataclass(frozen=True)
class SegmentToken:
    """Слово исходной реплики: нормализованные буквы и полуоткрытые смещения."""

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
    """Слова реплики теми же правилами, что ``parse_text``: дефис — граница.

    Ударные метки (``+``, U+0301, U+0300) не разрывают слово и не входят в
    ``text``, но остаются внутри диапазона ``[start, end)`` исходной строки.
    """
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


def _expected(report: dict[str, Any]) -> list[dict[str, Any]]:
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


def _interpolate(spans: list[tuple[float, float] | None], duration: float) -> list[tuple[float, float]]:
    """Заполнить пропуски пропорционально длине слов и сделать интервалы валидными."""
    count = len(spans)
    if not count:
        return []
    if duration <= 0:
        return [(0.0, 0.0)] * count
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
            start = left + step * offset
            end = left + step * (offset + 1)
            result[run_start + offset] = (start, end)
    # Нулевые длины и накопившиеся сдвиги: каждому слову ≥ 1 мс, порядок сохранён.
    fixed: list[tuple[float, float]] = []
    previous_end = 0.0
    for position, span in enumerate(result):
        assert span is not None
        start = min(max(0.0, span[0]), max(0.0, duration - 1.0))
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
    """Разложить ожидаемые слова отчёта по репликам.

    Возвращает ``words`` (в порядке индексов) и ``utterances``. У слова есть
    ``utteranceId``/``indexInUtterance`` и смещения ``charStart``/``charEnd``
    в исходной строке реплики, если токенизация совпала с отчётом.
    """
    expected = _expected(report)
    duration = float((report.get("audio") or {}).get("durationMs") or 0.0)
    items = [
        item for item in segments
        if isinstance(item, dict) and isinstance(item.get("id"), str) and isinstance(item.get("text"), str)
    ]
    tokens_by_segment: list[list[SegmentToken]] = []
    total = 0
    for item in items:
        tokens = segment_tokens(item["text"], strip_brackets)
        tokens_by_segment.append(tokens)
        total += len(tokens)

    mapping_ok = total == len(expected)
    spans: list[tuple[float, float] | None] = [_span(word) for word in expected]
    fixed = _interpolate(spans, duration) if mapping_ok else []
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
            same = token.text == word.get("text")
            mapped.append({
                "index": cursor,
                "word": word.get("text") or "",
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
