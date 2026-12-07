"""Ожидаемый текст: вырезание служебных меток и ударение по слову.

Метки Drama3 делятся на два вида:

- ``<emphasis>…</emphasis>`` — тег, содержимое произносится; тег вырезается,
  текст остаётся;
- ``[…]`` (режиссёрская ремарка) и ``{…}`` (SFX-метка) — содержимое не является
  речью и вырезается целиком; исходные метки попадают в ``ignoredTags``.

Ударение разрешается по слову, а не по всей реплике: QA не должен отвергать
клип из-за одного неразмеченного слова. Порядок: ``ё`` → явная метка U+0301 →
однозначный словарь (если передан) → отказ. Явная метка сильнее словаря;
расхождение с словарём — предупреждение, а не ошибка произнесения.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from stress_audio_qa.text_stress import VOWELS, Word, parse_text

from .types import ExpectedWord, QaOptions

TAG = re.compile(r"<[^<>]*>")
BRACKET = re.compile(r"\[[^\]]*\]")
BRACE = re.compile(r"\{[^\}]*\}")


@dataclass(frozen=True)
class TextResult:
    words: tuple[ExpectedWord, ...]
    cleaned: str
    ignored: tuple[str, ...]
    warnings: tuple[str, ...]


def clean_text(text: str, strip_brackets: bool = True) -> tuple[str, list[str], list[str]]:
    """Вырезать теги и служебные метки; вернуть очищенный текст, метки и предупреждения.

    ``strip_brackets=False`` оставляет содержимое ``[…]`` (полезно, если в книге
    квадратными скобками помечена произносимая речь); ``{…}`` вырезается всегда.
    """
    ignored: list[str] = [match.group(0) for match in TAG.finditer(text)]
    cleaned = TAG.sub(" ", text)
    for pattern in (BRACKET, BRACE) if strip_brackets else (BRACE,):
        ignored.extend(match.group(0) for match in pattern.finditer(cleaned))
        cleaned = pattern.sub(" ", cleaned)
    if not strip_brackets:
        # Квадратные скобки остаются как знаки, содержимое — произносимая речь.
        cleaned = cleaned.replace("[", " ").replace("]", " ")
    warnings: list[str] = []
    if cleaned.count("[") or cleaned.count("{"):
        warnings.append("unclosed_bracket")
    return re.sub(r"\s+", " ", cleaned).strip(), ignored, warnings


def _yo_ordinal(word: Word) -> int | None:
    """Номер гласной, на которой стоит ``ё``; None — нет ``ё`` или их несколько."""
    ordinal = 0
    found: list[int] = []
    for letter in word.letters:
        if letter in VOWELS:
            if letter == "ё":
                found.append(ordinal)
            ordinal += 1
    return found[0] if len(found) == 1 else None


def _dictionary_entry(dictionary, letters: str):
    if dictionary is None:
        return None
    return dictionary.lookup(letters)


def expected_words(text: str, options: QaOptions) -> TextResult:
    """Разобрать ожидаемый текст на слова с ударением и источником решения."""
    cleaned, ignored, warnings = clean_text(text, options.strip_brackets)
    result: list[ExpectedWord] = []
    for index, word in enumerate(parse_text(cleaned)):
        if word.foreign:
            result.append(ExpectedWord(index, word.letters, 0, None, "unsupported", warning="foreign", foreign=True))
            continue
        if word.n_vowels == 0:
            result.append(ExpectedWord(index, word.letters, 0, None, "none"))
            continue
        marked = [position for position, mark in enumerate(word.marks) if mark]
        yo = _yo_ordinal(word)
        if word.bad_mark:
            result.append(ExpectedWord(index, word.letters, word.n_vowels, None, "bad_mark", warning="bad_mark"))
            continue
        if yo is not None:
            conflict = any(position != yo for position in marked)
            result.append(ExpectedWord(
                index, word.letters, word.n_vowels, yo, "yo",
                warning="label_conflict" if conflict else None,
            ))
            continue
        if len(marked) == 1:
            warning = None
            entry = _dictionary_entry(options.dictionary, word.letters)
            if entry is not None and not entry.homograph and len(entry.positions) == 1 and marked[0] not in entry.positions:
                warning = "label_conflict"
            result.append(ExpectedWord(index, word.letters, word.n_vowels, marked[0], "corpus", warning=warning))
            continue
        if len(marked) > 1:
            result.append(ExpectedWord(index, word.letters, word.n_vowels, None, "ambiguous", warning="multi_mark"))
            continue
        if word.n_vowels == 1:
            result.append(ExpectedWord(index, word.letters, 1, 0, "single"))
            continue
        entry = _dictionary_entry(options.dictionary, word.letters)
        if entry is not None and not entry.homograph and len(entry.positions) == 1:
            result.append(ExpectedWord(index, word.letters, word.n_vowels, entry.positions[0], "dictionary"))
        elif entry is not None and entry.homograph:
            result.append(ExpectedWord(index, word.letters, word.n_vowels, None, "homograph", warning="homograph"))
        elif entry is not None and len(entry.positions) > 1:
            result.append(ExpectedWord(index, word.letters, word.n_vowels, None, "ambiguous", warning="multi_dictionary"))
        else:
            result.append(ExpectedWord(index, word.letters, word.n_vowels, None, "unmarked", warning="unmarked"))
    return TextResult(tuple(result), cleaned, tuple(ignored), tuple(warnings))


def vowel_positions(letters: str) -> list[int]:
    """Позиции гласных букв в слове (индексы символов)."""
    return [index for index, letter in enumerate(letters) if letter in VOWELS]


def vowel_ordinals(letters: str) -> dict[int, int]:
    """Позиция символа-гласной → её номер среди гласных слова."""
    result: dict[int, int] = {}
    ordinal = 0
    for index, letter in enumerate(letters):
        if letter in VOWELS:
            result[index] = ordinal
            ordinal += 1
    return result
