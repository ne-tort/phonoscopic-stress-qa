"""Текст с ударениями: разбор корпусных нотаций и разрешение ударения по словарю.

Поддерживаются две нотации, встречающиеся в корпусах и словарях:

- RUSLAN: комбинируемый акут ``U+0301`` сразу после ударной гласной;
- betterset и словарь RUAccent: знак ``+`` непосредственно перед ударной гласной.

Буква ``ё`` отдельной метки не требует — она всегда ударная. Слова нарезаются по
любому небуквенному символу (дефис тоже граница), токены с цифрами и буквами
других алфавитов помечаются как ``foreign`` и в буквенные цели не попадают.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Protocol

ACUTE = "\u0301"
GRAVE = "\u0300"
PLUS = "+"
VOWELS = "аеёиоуыэюя"
LETTERS = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")


@dataclass(frozen=True)
class Word:
    """Слово после разбора: буквы в нижнем регистре и метки корпуса по гласным."""

    letters: str
    marks: tuple[bool, ...]
    foreign: bool = False
    bad_mark: bool = False

    @property
    def n_vowels(self) -> int:
        return len(self.marks)


def parse_text(text: str) -> list[Word]:
    """Разобрать текст на слова с метками ударения корпуса.

    «Плохая» метка (``+`` перед согласной или в конце токена, акут на согласной)
    не выбрасывает слово, а помечает его ``bad_mark`` — реплику с таким словом
    исключает уже :func:`resolve_stress`.
    """
    words: list[Word] = []
    letters: list[str] = []
    marks: list[bool] = []
    bad = False
    pending_plus = False
    foreign: list[str] = []

    def flush_word() -> None:
        nonlocal letters, marks, bad
        if letters:
            words.append(Word("".join(letters), tuple(marks), False, bad))
        letters, marks, bad = [], [], False

    def flush_foreign() -> None:
        nonlocal foreign
        if foreign:
            words.append(Word("".join(foreign), (), True, False))
        foreign = []

    def flag_stray_plus() -> None:
        nonlocal pending_plus
        if pending_plus and words:
            words[-1] = Word(words[-1].letters, words[-1].marks, words[-1].foreign, True)
        pending_plus = False

    for char in unicodedata.normalize("NFC", text).lower():
        if char == PLUS:
            pending_plus = True
        elif char == ACUTE:
            if letters:
                if letters[-1] in VOWELS:
                    marks[-1] = True
                else:
                    bad = True
            pending_plus = False
        elif char == GRAVE:
            continue  # второстепенное ударение не моделируется
        elif char in LETTERS:
            flush_foreign()
            if pending_plus and char not in VOWELS:
                bad = True
            letters.append(char)
            if char in VOWELS:
                marks.append(pending_plus)
            pending_plus = False
        elif char.isalnum():
            flush_word()
            foreign.append(char)
        else:
            flush_word()
            flag_stray_plus()
    flush_word()
    flush_foreign()
    flag_stray_plus()
    return words


def render_acute(letters: str, ordinal: int) -> str:
    """Вернуть слово с акутом после гласной с номером ``ordinal`` (с нуля)."""
    if ordinal < 0:
        raise ValueError("ordinal должен быть неотрицательным")
    position = 0
    for index, char in enumerate(letters):
        if char in VOWELS:
            if position == ordinal:
                return letters[: index + 1] + ACUTE + letters[index + 1 :]
            position += 1
    raise ValueError(f"В слове «{letters}» нет гласной с номером {ordinal}")


class Dictionary(Protocol):
    def lookup(self, letters: str) -> "AccentEntry | None": ...


@dataclass(frozen=True)
class ResolvedWord:
    letters: str
    stress: tuple[bool, ...]
    source: str  # corpus | yo | dictionary | unmarked | none | foreign
    foreign: bool = False


@dataclass(frozen=True)
class ResolvedText:
    words: tuple[ResolvedWord, ...]
    status: str  # ok либо первая причина отказа
    problems: tuple[tuple[str, str], ...]
    letters_only: bool

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def resolve_stress(words: list[Word], dictionary: Dictionary) -> ResolvedText:
    """Назначить каждому слову ударение или честно отказаться от реплики.

    Порядок для слова с гласными: ``ё`` → метка корпуса → однозначный словарь.
    Метка корпуса, расходящаяся с единственной позицией словаря (слово не омограф),
    — конфликт разметки; неразрешённое многосложное слово — отказ. Оба случая
    попадают в ``problems`` и не пропускаются молча.
    """
    resolved: list[ResolvedWord] = []
    problems: list[tuple[str, str]] = []
    status = "ok"
    letters_only = True

    def fail(word: Word, reason: str) -> None:
        nonlocal status
        problems.append((word.letters, reason))
        if status == "ok":
            status = reason

    for word in words:
        if word.foreign:
            letters_only = False
            resolved.append(ResolvedWord(word.letters, (), "foreign", True))
            continue
        if word.bad_mark:
            fail(word, "bad_mark")
            resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
            continue
        if "ё" in word.letters:
            yo = tuple(char == "ё" for char in word.letters if char in VOWELS)
            if any(mark and not is_yo for mark, is_yo in zip(word.marks, yo)):
                fail(word, "label_conflict")
            resolved.append(ResolvedWord(word.letters, yo, "yo"))
            continue
        if word.n_vowels == 0:
            resolved.append(ResolvedWord(word.letters, (), "none"))
            continue
        marked = [index for index, mark in enumerate(word.marks) if mark]
        entry = dictionary.lookup(word.letters)
        if len(marked) == 1:
            if entry is not None and not entry.homograph and marked[0] not in entry.positions:
                fail(word, "label_conflict")
                resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
                continue
            resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
        elif len(marked) > 1:
            fail(word, "multi_mark")
            resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
        elif word.n_vowels == 1:
            resolved.append(ResolvedWord(word.letters, (False,), "unmarked"))
        elif entry is not None and not entry.homograph and len(entry.positions) == 1:
            stress = [False] * word.n_vowels
            stress[entry.positions[0]] = True
            resolved.append(ResolvedWord(word.letters, tuple(stress), "dictionary"))
        else:
            fail(word, "unresolved")
            resolved.append(ResolvedWord(word.letters, (False,) * word.n_vowels, "none"))
    return ResolvedText(tuple(resolved), status, tuple(problems), letters_only)
