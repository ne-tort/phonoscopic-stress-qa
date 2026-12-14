"""Текст для проверки произношения: очистка разметки и ударение.

Разметка текста (``<emphasis>``, ``[angry]``, ``{sfx-1}``) не должна
попадать в ожидаемые телефоны: латиница из тега стала бы OOV-словом. Семантика
очистки повторяет ``stress_audio_qa.qa.text.clean_text``, но модуль не тянет
тяжёлый ``qa``-пакет (учительский движок) — фасаду он не нужен.

Ударение задаётся тремя способами, в порядке приоритета: аргумент ``stress``
(номер гласной по словам), метки в тексте (акут/``+``/``ё``), однозначная
позиция в лексиконе. Слово без метки и с омографией остаётся без ударения —
это честное «не проверить», а не догадка.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Sequence

from stress_audio_qa import inventory
from stress_audio_qa.mobile.assessment import ExpectedPhone, ExpectedWord
from stress_audio_qa.mobile.lexicon import word_stress
from stress_audio_qa.text_stress import VOWELS, Word, parse_text, render_acute

TAG = re.compile(r"<[^<>]*>")
BRACKET = re.compile(r"\[[^\[\]]*\]")
BRACE = re.compile(r"\{[^{}]*\}")


def clean_text(text: str, strip_brackets: bool = True) -> tuple[str, list[str], list[str]]:
    """Вырезать теги и служебные метки.

    ``strip_brackets=False`` оставляет содержимое ``[…]`` как произносимую речь
    (квадратными скобками иногда помечена реплика, а не ремарка);
    ``{…}`` вырезается всегда — это SFX-маркеры.
    """
    ignored: list[str] = [match.group(0) for match in TAG.finditer(text)]
    cleaned = TAG.sub(" ", text)
    for pattern in (BRACKET, BRACE) if strip_brackets else (BRACE,):
        ignored.extend(match.group(0) for match in pattern.finditer(cleaned))
        cleaned = pattern.sub(" ", cleaned)
    if not strip_brackets:
        cleaned = cleaned.replace("[", " ").replace("]", " ")
    warnings: list[str] = []
    if cleaned.count("<") or cleaned.count("[") or cleaned.count("{"):
        warnings.append("unclosed_markup")
    return re.sub(r"\s+", " ", cleaned).strip(), ignored, warnings


def _render(word: Word, ordinal: int) -> str:
    """Слово с акутом; ``ё`` уже ударна — второй знак не нужен."""
    vowel = 0
    for letter in word.letters:
        if letter in VOWELS:
            if vowel == ordinal:
                return word.letters if letter == "ё" else render_acute(word.letters, ordinal)
            vowel += 1
    raise ValueError(f"В слове «{word.letters}» нет гласной с номером {ordinal}")


def _stress_ordinal(word: Word, lexicon, override: int | None) -> int | None:
    if override is not None:
        return override
    if word.foreign:
        return None
    marked = word_stress(word)
    if marked >= 0:
        return marked
    entry = lexicon.lookup(word.letters, None)
    if entry is None or entry.stress < 0:
        return None
    return entry.stress


def stressed_words(
    text: str,
    lexicon,
    stress: Sequence[int | None] | None = None,
) -> tuple[list[Word], list[str | None], str, list[int]]:
    """Разобрать текст и вернуть слова с акутами.

    Возвращает ``(words, per_word, display, unmarked)``: ``per_word[i]`` —
    слово с акутом или ``None``, если позиция неизвестна; ``display`` —
    каноническая запись словами через пробел (без пунктуации и регистра);
    ``unmarked`` — индексы слов без ударения.
    """
    words = parse_text(text)
    overrides = _validate_overrides(stress, len(words))
    per_word: list[str | None] = []
    unmarked: list[int] = []
    for index, word in enumerate(words):
        if word.foreign:
            per_word.append(None)
            unmarked.append(index)
            continue
        ordinal = _stress_ordinal(word, lexicon, overrides[index])
        if ordinal is None:
            per_word.append(None)
            unmarked.append(index)
            continue
        if not 0 <= ordinal < word.n_vowels:
            raise ValueError(
                f"Слово {index} «{word.letters}»: ударение {ordinal} вне гласных (0..{word.n_vowels - 1})"
            )
        per_word.append(_render(word, ordinal))
    display = " ".join(marked if marked is not None else words[index].letters for index, marked in enumerate(per_word))
    return words, per_word, display, unmarked


def _validate_overrides(stress: Sequence[int | None] | None, words: int) -> list[int | None]:
    if stress is None:
        return [None] * words
    values = list(stress)
    if len(values) != words:
        raise ValueError(f"stress: нужно {words} значений по словам, получено {len(values)}")
    for index, value in enumerate(values):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"stress[{index}]: ожидается int или null")
        if value < 0:
            raise ValueError(f"stress[{index}]: номер гласной не может быть отрицательным")
    return values


def apply_stress_overrides(
    phones: Sequence[ExpectedPhone],
    words: Sequence[ExpectedWord],
    stress: Sequence[int | None] | None,
) -> tuple[list[ExpectedPhone], int]:
    """Перекрыть ударение ожидаемых телефонов номерами гласных по словам.

    Метки в тексте остаются, если для слова передан ``None``. OOV-слову
    (пустой диапазон телефонов) ударение задать нельзя — это ошибка вызова,
    а не молчаливый пропуск.
    """
    overrides = _validate_overrides(stress, len(words))
    result = list(phones)
    applied = 0
    for word_index, (word, ordinal) in enumerate(zip(words, overrides)):
        if ordinal is None:
            continue
        if word.start == word.end:
            raise ValueError(f"Слово {word_index} «{word.text}» вне лексикона: ударение не задать")
        vowels = [
            index for index in range(word.start, word.end)
            if result[index].token in inventory.BASE_VOWELS
        ]
        if not vowels:
            raise ValueError(f"Слово {word_index} «{word.text}»: нет гласных телефонов")
        if ordinal >= len(vowels):
            raise ValueError(
                f"Слово {word_index} «{word.text}»: ударение {ordinal} вне гласных (0..{len(vowels) - 1})"
            )
        for position, phone_index in enumerate(vowels):
            result[phone_index] = replace(result[phone_index], stress=1 if position == ordinal else 0)
        applied += 1
    return result, applied


def vowel_ordinal(phones: Sequence[ExpectedPhone], word: ExpectedWord, phone_index: int | None) -> int | None:
    """Номер гласной для индекса телефона внутри слова (для отчёта).

    ``phones`` — весь список ожидаемых телефонов, ``phone_index`` — локальный
    индекс телефона внутри слова. ``None`` — телефон не найден/не гласный.
    """
    if phone_index is None or not 0 <= phone_index < word.end - word.start:
        return None
    ordinal = 0
    for index in range(word.start, word.end):
        if phones[index].token in inventory.BASE_VOWELS:
            if index - word.start == phone_index:
                return ordinal
            ordinal += 1
    return None
