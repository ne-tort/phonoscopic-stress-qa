"""Ограниченные фонемные правила для двухсложного диагностического корпуса."""

from __future__ import annotations

from .features import VOWEL_TOKENS

RUSSIAN_VOWELS = "аеёиоуыэюя"
STRESSED = {"а": "a", "о": "o", "у": "u", "ю": "u", "и": "i", "ы": "ɨ", "е": "ɛ", "э": "ɛ", "я": "a", "ё": "o"}
UNSTRESSED = {"и": "ɪ", "ы": "ɪ", "е": "ɪ", "э": "ɪ", "я": "ɪ", "ё": "ɪ", "у": "ʊ", "ю": "ʊ"}


def two_stress_hypotheses(word: str, surface_tokens: list[str]) -> tuple[list[str], list[str]]:
    """Построить две гипотезы, сохранив согласные наблюдаемого surface token list.

    Правила предназначены только для controlled corpus: не учитывают все
    фонетические контексты русского языка и не заменяют полноценный G2P.
    """
    vowel_letters = [letter for letter in word.lower() if letter in RUSSIAN_VOWELS]
    vowel_positions = [index for index, token in enumerate(surface_tokens) if token in VOWEL_TOKENS]
    if len(vowel_letters) != 2 or len(vowel_positions) != 2:
        raise ValueError("Нужны слово и surface token list ровно с двумя гласными")
    variants = [list(surface_tokens), list(surface_tokens)]
    for stress_index in (0, 1):
        for vowel_index, (letter, position) in enumerate(zip(vowel_letters, vowel_positions)):
            if vowel_index == stress_index:
                token = STRESSED[letter]
            elif letter in "ао":
                token = "ɐ" if vowel_index + 1 == stress_index else "ə"
            else:
                token = UNSTRESSED[letter]
            variants[stress_index][position] = token
    return variants[0], variants[1]
