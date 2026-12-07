"""Дифф «ожидаемые слова ↔ свободно распознанные» и диагностика границ.

Слова сравниваются как строки букв без знаков ударения. Никакой нечёткости:
одна заменённая буква — уже ``substituted``. Отдельно распознаются чистые
артефакты границ: два ожидаемых слова склеены в одно (``boundary_merged``) или
одно ожидаемое разрезано на два (``boundary_split``). Если конкатенация совпадает
по буквам, это не искажение произнесения, а разница токенизации (дефис, пробел).
"""

from __future__ import annotations

from stress_audio_qa import evaluation
from stress_audio_qa.verdict import Verdict

from .types import DiffRow, ExpectedWord, FreeWord


def letter_ops(expected: str, recognized: str) -> tuple[int, list[dict]]:
    """Пооперационный дифф букв слова; ``distance`` — число замен/вставок/удалений."""
    distance, pairs = evaluation.levenshtein_align(list(expected), list(recognized))
    ops: list[dict] = []
    for expected_index, recognized_index in pairs:
        if expected_index is None:
            op, expected_char, recognized_char = "insert", None, recognized[recognized_index]
        elif recognized_index is None:
            op, expected_char, recognized_char = "delete", expected[expected_index], None
        elif expected[expected_index] == recognized[recognized_index]:
            op, expected_char, recognized_char = "equal", expected[expected_index], recognized[recognized_index]
        else:
            op, expected_char, recognized_char = "substitute", expected[expected_index], recognized[recognized_index]
        ops.append({
            "op": op,
            "expected": expected_char,
            "recognized": recognized_char,
            "expectedPos": expected_index,
            "recognizedPos": recognized_index,
        })
    return distance, ops


def _row(expected: ExpectedWord | None, recognized: FreeWord | None, status: str, verdict: Verdict) -> DiffRow:
    expected_text = expected.text if expected is not None else None
    recognized_text = recognized.text if recognized is not None else None
    distance = None
    ops: list[dict] = []
    if status == "substituted" and expected_text is not None and recognized_text is not None:
        distance, ops = letter_ops(expected_text, recognized_text)
    elif status == "missing" and expected_text is not None:
        distance = len(expected_text)
    elif status == "extra" and recognized_text is not None:
        distance = len(recognized_text)
    elif status == "exact":
        distance = 0
    return DiffRow(
        expected_index=expected.index if expected is not None else None,
        recognized_index=None,
        status=status,
        verdict=verdict,
        expected_text=expected_text,
        recognized_text=recognized_text,
        distance=distance,
        ops=ops,
    )


def _next(row: DiffRow) -> int | None:
    return None if row.expected_index is None else row.expected_index + 1


def _mark_merged(row: DiffRow, following: DiffRow) -> None:
    """Склеенное слово принадлежит обоим ожидаемым: общий индекс и текст распознанного."""
    recognized_index = row.recognized_index if row.recognized_index is not None else following.recognized_index
    recognized_text = row.recognized_text if row.recognized_text is not None else following.recognized_text
    row.recognized_index = following.recognized_index = recognized_index
    row.recognized_text = following.recognized_text = recognized_text
    row.status = following.status = "boundary_merged"
    row.verdict = following.verdict = Verdict.PASS
    row.warning = following.warning = "boundary_merged"
    row.distance = following.distance = 0
    row.ops, following.ops = [], []


def _boundary(rows: list[DiffRow]) -> list[DiffRow]:
    """Разметить склейку/разрез двух соседних слов, если буквы совпали точно."""
    for index in range(len(rows) - 1):
        row, following = rows[index], rows[index + 1]
        if row.status == "unsupported" or following.status == "unsupported":
            continue
        if row.status == "substituted" and following.status == "missing" and following.expected_index == _next(row):
            if row.recognized_text == (row.expected_text or "") + (following.expected_text or ""):
                _mark_merged(row, following)
        elif row.status == "substituted" and following.status == "extra":
            if row.expected_text == (row.recognized_text or "") + (following.recognized_text or ""):
                row.status = following.status = "boundary_split"
                row.verdict = following.verdict = Verdict.PASS
                row.warning = following.warning = "boundary_split"
                row.distance = following.distance = 0
                row.ops, following.ops = [], []
                row.recognized_text = row.expected_text
        elif row.status == "missing" and following.status == "substituted" and following.expected_index == _next(row):
            if following.recognized_text == (row.expected_text or "") + (following.expected_text or ""):
                _mark_merged(row, following)
        elif row.status == "extra" and following.status == "substituted":
            if following.expected_text == (row.recognized_text or "") + (following.recognized_text or ""):
                row.status = following.status = "boundary_split"
                row.verdict = following.verdict = Verdict.PASS
                row.warning = following.warning = "boundary_split"
                row.distance = following.distance = 0
                row.ops, following.ops = [], []
                following.recognized_text = following.expected_text
    return rows


def diff_words(expected: list[ExpectedWord], recognized: list[FreeWord]) -> list[DiffRow]:
    """Сопоставить поддерживаемые ожидаемые слова свободному выводу.

    Неподдерживаемые слова (цифры, латиница) не участвуют в выравнивании и
    получают ``unsupported``/UNKNOWN. Лишние распознанные слова — ``extra``/FAIL.
    """
    supported = [word for word in expected if word.supported]
    distance, pairs = evaluation.levenshtein_align([word.text for word in supported], [word.text for word in recognized])
    rows: list[DiffRow] = []
    for expected_index, recognized_index in pairs:
        if expected_index is None:
            row = _row(None, recognized[recognized_index], "extra", Verdict.FAIL)
            row.recognized_index = recognized_index
        elif recognized_index is None:
            row = _row(supported[expected_index], None, "missing", Verdict.FAIL)
        elif supported[expected_index].text == recognized[recognized_index].text:
            row = _row(supported[expected_index], recognized[recognized_index], "exact", Verdict.PASS)
            row.recognized_index = recognized_index
        else:
            row = _row(supported[expected_index], recognized[recognized_index], "substituted", Verdict.FAIL)
            row.recognized_index = recognized_index
        rows.append(row)
    rows = _boundary(rows)
    by_expected = {row.expected_index: row for row in rows if row.expected_index is not None}
    result: list[DiffRow] = []
    for word in expected:
        if not word.supported:
            result.append(_row(word, None, "unsupported", Verdict.UNKNOWN))
        elif word.index in by_expected:
            result.append(by_expected[word.index])
    result.extend(row for row in rows if row.expected_index is None)
    return result


def match_of(rows: list[DiffRow], expected_index: int | None, recognized_index: int | None = None) -> DiffRow | None:
    """Найти строку диффа по ожидаемому (или распознанному) индексу."""
    for row in rows:
        if expected_index is not None and row.expected_index == expected_index:
            return row
        if recognized_index is not None and row.recognized_index == recognized_index:
            return row
    return None
