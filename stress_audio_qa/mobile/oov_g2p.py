"""G2P-фолбэк для слов вне лексикона: письмо → телефоны учителя.

Лексикон собран из train-целей и OOV-слово раньше давало ``UNKNOWN`` целой
реплике. Здесь — rule-based G2P (вендоренная MIT-версия nsu-ai/russian_g2p):
он не заменяет словарь, а даёт **оценку** произношения для слова, которого в
словаре нет. Телефоны G2P переводятся в инвентарь учителя; ударение берётся
из текста (акут/``+``/``ё``), без метки все гласные запрашиваются полными, а
признак ударения не выставляется.

Важно: G2P — приближение, а не эталон. Слова, размеченные этим модулем,
помечаются как ``g2p``; оценки замен/пропусков на них — предупреждения, а не
ошибки вердикта. Иначе шум G2P и ошибки модели на редких именах превращались
бы в ложные ISSUES.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from stress_audio_qa import inventory
from stress_audio_qa.mobile.g2p_vendor import Grapheme2Phoneme
from stress_audio_qa.text_stress import VOWELS

_G2P = Grapheme2Phoneme()
_ALLOWED = re.compile(r"[^" + re.escape("".join(sorted(inventory.RUSSIAN_LETTERS))) + r"]")

# G2P-токены → инвентарь учителя (91 телефон). Нулевой суффикс у согласных —
# мягкость, у гласных — ударение; ``l`` — долгота. Твёрдый [l] у G2P — ``l``
# (в учителе ``ɫ``), ``DZH`` — аффрикат «дж», который teacher-выравнивание
# схлопывает в ``ʐ`` (так размечен «азербайджан» в train-целях).
_IPA: dict[str, str] = {
    "A": "a", "E": "e", "I": "i", "O": "o", "U": "u", "Y": "ɨ",
    "A0": "a", "E0": "e", "I0": "i", "O0": "o", "U0": "u", "Y0": "ɨ",
    "P": "p", "B": "b", "T": "t̪", "D": "d̪", "K": "k", "G": "ɡ",
    "KH": "x", "GH": "ɣ", "F": "f", "V": "v", "S": "s̪", "Z": "z̪",
    "SH": "ʂ", "ZH": "ʐ", "TS": "t̪s̪", "TSH": "tʂ", "DZH": "ʐ",
    "M": "m", "N": "n̪", "L": "ɫ", "l": "ɫ", "R": "r", "J": "j",
    "SH0": "ɕː", "ZH0": "ʑː", "TS0": "tsʲ", "TSH0": "tɕ", "DZH0": "dʲ",
}
# Мягкие и долгие варианты, которых нет в базовой таблице.
_SOFT = {
    "P0": "pʲ", "B0": "bʲ", "T0": "tʲ", "D0": "dʲ", "K0": "c", "G0": "ɟ",
    "KH0": "ç", "GH0": "ɣ", "F0": "fʲ", "V0": "vʲ", "S0": "sʲ", "Z0": "zʲ",
    "M0": "mʲ", "N0": "ɲ", "L0": "ʎ", "R0": "rʲ", "J0": "j",
}
_IPA.update(_SOFT)
# Гласные G2P: полные и с нулевым суффиксом (ударные).
_VOWEL_TOKENS = frozenset(("A", "A0", "E", "E0", "I", "I0", "O", "O0", "U", "U0", "Y", "Y0"))


@dataclass(frozen=True)
class G2PResult:
    """Телефоны слова и позиция ударной гласной (индекс телефона или -1)."""

    phones: tuple[str, ...]
    stress: int
    stressed: int


def _clean(word: str) -> str:
    return _ALLOWED.sub("", word.lower().replace("ё", "ё"))


def _accented(word: str, stress: int | None) -> str | None:
    """Вставить ``+`` после ударной гласной; без ударения — после всех.

    Все гласные с ``+`` заставляют G2P выдать полные (нередуцированные)
    гласные. Это нужно, когда позиция ударения неизвестна: редукцию потом
    разрешает слой допустимых замен, а не догадка G2P.
    """
    vowels = [letter for letter in word if letter in VOWELS]
    if not vowels:
        return word
    if stress is not None and stress >= len(vowels):
        return None
    out: list[str] = []
    ordinal = 0
    for letter in word:
        out.append(letter)
        if letter in VOWELS:
            if stress is None or ordinal == stress:
                out.append("+")
            ordinal += 1
    return "".join(out)


def _token_to_ipa(token: str) -> str | None:
    exact = _SOFT.get(token) or _IPA.get(token)
    if exact is not None:
        return exact
    if token.endswith("l"):
        base = _SOFT.get(token[:-1]) or _IPA.get(token[:-1])
        if base is not None:
            return base + "ː"
    return None


@lru_cache(maxsize=8192)
def g2p_entry(word: str, stress: int | None = None) -> G2PResult | None:
    """Слово → телефоны учителя. ``None`` — G2P/маппинг не справился.

    ``stress`` — номер ударной гласной (0-based), ``None`` или -1 — неизвестно.
    Для неизвестного ударения возвращается ``stress=-1`` и ``stressed=-1``:
    проверка ударения по такому слову не проводится.
    """
    cleaned = _clean(word)
    if not cleaned:
        return None
    known = stress is not None and stress >= 0
    accented = _accented(cleaned, stress if known else None)
    if accented is None:
        return None
    try:
        raw = _G2P.word_to_phonemes(accented)
    except Exception:
        return None
    phones: list[str] = []
    vowel_tokens: list[int] = []
    for token in raw:
        ipa = _token_to_ipa(token)
        if ipa is None:
            return None
        if token in _VOWEL_TOKENS:
            vowel_tokens.append(len(phones))
        phones.append(ipa)
    if not phones:
        return None
    if not known:
        return G2PResult(tuple(phones), -1, -1)
    vowels = [letter for letter in cleaned if letter in VOWELS]
    if len(vowels) != len(vowel_tokens) or not 0 <= stress < len(vowel_tokens):
        # G2P схлопнул/добавил гласную относительно букв: позицию ударения
        # восстановить нельзя, но телефоны для проверки полноты годятся.
        return G2PResult(tuple(phones), -1, -1)
    return G2PResult(tuple(phones), int(stress), vowel_tokens[int(stress)])
