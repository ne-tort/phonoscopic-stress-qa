"""Допустимые замены телефонов: что считать нормой, а что ошибкой произношения.

Модель различает 91 fine-аллофон, поэтому прямое сравнение «токен == токен»
даёт ложные срабатывания на нормативной редукции, оглушении и палатализации.
Здесь — контекстные правила: ударная гласная обязана быть полной, безударная
может редуцироваться; конечное оглушение и ассимиляция по звонкости допустимы;
различие только по палатализации/долготе — предупреждение, а не ошибка.

Правила консервативные: всё, что не описано явно, считается ошибкой. Это
лучше, чем молча пропустить реальную замену; расширение таблиц — отдельная
задача с данными.
"""

from __future__ import annotations

from dataclasses import dataclass

from stress_audio_qa import align, inventory

OK = "ok"
NEAR = "near"
ERROR = "error"

# Группы полных гласных: аллофоны одной фонемы. ``æ`` — [a] после мягких,
# ``ɛ``/``e`` — одна фонема «е» (обе допустимы и под ударением).
FULL_GROUPS: dict[str, frozenset[str]] = {
    "a": frozenset(("a", "æ")),
    "e": frozenset(("e", "ɛ")),
    "i": frozenset(("i",)),
    "ɨ": frozenset(("ɨ",)),
    "o": frozenset(("o",)),
    "u": frozenset(("u",)),
    "ɵ": frozenset(("ɵ",)),
    "ʉ": frozenset(("ʉ",)),
}

# Редуцированная гласная → полные группы, из которых она получается.
REDUCED_SOURCES: dict[str, frozenset[str]] = {
    "ɐ": frozenset(("a", "o")),
    "ə": frozenset(("a", "o")),
    "ɪ": frozenset(("e", "i", "ɨ")),
    "ʊ": frozenset(("u",)),
}

# Пары «звонкий ↔ глухой» по семействам согласных.
VOICING_PAIRS: dict[str, str] = {
    "b": "p", "p": "b",
    "v": "f", "f": "v",
    "ɡ": "k", "k": "ɡ",
    "d": "t", "t": "d",
    "ʐ": "ʂ", "ʂ": "ʐ",
    "z": "s", "s": "z",
    "ʑ": "ɕ", "ɕ": "ʑ",
    "ɣ": "x", "x": "ɣ",
    "ɟ": "c", "c": "ɟ",
    "dz": "ts", "ts": "dz",
    "dʐ": "tʂ", "tʂ": "dʐ",
}

SPECIAL = frozenset((inventory.WORD_BOUNDARY, inventory.UNK, inventory.PAD, "spn"))


@dataclass(frozen=True)
class Comparison:
    """Результат сравнения ожидаемого и услышанного телефона."""

    status: str
    cost: float
    reason: str

    @property
    def ok(self) -> bool:
        return self.status == OK

    @property
    def error(self) -> bool:
        return self.status == ERROR


def token_class(token: str) -> str:
    """Класс токена: ``vowel_full``, ``vowel_reduced``, ``consonant``, ``special``."""
    if inventory.is_stressed(token):
        token = inventory.base_form(token)
    if token in inventory.FULL_VOWELS:
        return "vowel_full"
    if token in inventory.REDUCED_VOWELS:
        return "vowel_reduced"
    if token in SPECIAL:
        return "special"
    return "consonant"


def vowel_group(token: str) -> str | None:
    """Полная гласная → ключ группы; редуцированная → None."""
    for key, members in FULL_GROUPS.items():
        if token in members:
            return key
    return None


def _vowel_compare(expected: str, observed: str, stress: int) -> Comparison:
    """Сравнение гласных с учётом ударности ожидаемой позиции."""
    if expected == observed:
        return Comparison(OK, 0.0, "same")
    expected_group = vowel_group(expected)
    observed_group = vowel_group(observed)
    expected_reduced = expected in inventory.REDUCED_VOWELS
    observed_reduced = observed in inventory.REDUCED_VOWELS

    if expected_group is not None and observed_group is not None:
        # Две полные гласные: допустимы только внутри группы (``e``/``ɛ``, ``a``/``æ``).
        if expected_group == observed_group:
            return Comparison(OK, 0.0, "allophone")
        # ``ɵ`` — каноническая реализация «ё» после мягких; TTS и дикторы
        # часто читают её как ``e``/``ɛ`` или ``o``. Это чтение одной фонемы,
        # а не подмена «е» ↔ «о»: мост только через ``ɵ``.
        if (expected == "ɵ" and observed_group in ("e", "o")) or (
            observed == "ɵ" and expected_group in ("e", "o")
        ):
            return Comparison(OK, 0.0, "yo_allophone")
        return Comparison(ERROR, 1.0, "vowel_substitution")

    if expected_group is not None and observed_reduced:
        if stress == 1:
            return Comparison(ERROR, 1.0, "stressed_reduced")
        if expected_group in REDUCED_SOURCES.get(observed, frozenset()):
            return Comparison(OK, 0.0, "reduction")
        return Comparison(ERROR, 1.0, "wrong_reduction")

    if expected_reduced and observed_group is not None:
        if expected_group_of := REDUCED_SOURCES.get(expected):
            if observed_group in expected_group_of:
                # Нормативная редукция в лексиконе, а сказано полнее: гиперкоррекция,
                # но не ошибка звука. Под ударением это заметнее — предупреждение.
                return Comparison(NEAR if stress == 1 else OK, 0.25, "overarticulation")
        return Comparison(ERROR, 1.0, "vowel_substitution")

    # Обе редуцированные: допустимы внутри общего источника (ɐ/ə) или ɪ.
    if expected_reduced and observed_reduced:
        if expected == observed:
            return Comparison(OK, 0.0, "same")
        if set(REDUCED_SOURCES.get(expected, ())) & set(REDUCED_SOURCES.get(observed, ())):
            return Comparison(OK, 0.0, "reduction_variant")
        return Comparison(ERROR, 1.0, "wrong_reduction")

    return Comparison(ERROR, 1.0, "vowel_substitution")


def _consonant_compare(
    expected: str,
    observed: str,
    *,
    word_final: bool,
    next_token: str | None,
) -> Comparison:
    """Сравнение согласных: семейство, палатализация, долгота, озвончение."""
    if expected == observed:
        return Comparison(OK, 0.0, "same")
    expected_family = align.family(expected)
    observed_family = align.family(observed)
    if expected_family == observed_family:
        # Различие только в палатализации/долготе/диакритике места.
        if expected.replace("ʲ", "").replace("ː", "") != observed.replace("ʲ", "").replace("ː", ""):
            return Comparison(NEAR, 0.25, "diacritic")
        return Comparison(NEAR, 0.25, "palatalization_or_length")
    if VOICING_PAIRS.get(expected_family) == observed_family:
        if word_final:
            return Comparison(OK, 0.0, "final_devoicing")
        if next_token is not None and token_class(next_token) == "consonant":
            # Ассимиляция по звонкости перед согласной — норма.
            return Comparison(OK, 0.0, "voicing_assimilation")
        return Comparison(NEAR, 0.25, "voicing")
    return Comparison(ERROR, 1.0, "consonant_substitution")


def compare(
    expected: str,
    observed: str,
    *,
    expected_stress: int = -1,
    word_final: bool = False,
    next_token: str | None = None,
) -> Comparison:
    """Сравнить ожидаемый телефон с услышанным.

    ``expected_stress``: 1 — ударная гласная, 0 — безударная, -1 — согласная
    или неизвестно. ``word_final`` — телефон в абсолютном конце слова (там
    оглушение обязательно). ``next_token`` — следующий ожидаемый телефон для
    ассимиляции по звонкости.
    """
    expected = inventory.base_form(expected)
    observed = inventory.base_form(observed)
    expected_class = token_class(expected)
    observed_class = token_class(observed)
    if expected_class == "special" or observed_class == "special":
        return Comparison(ERROR if expected != observed else OK, 1.0, "special_token")
    if expected_class.startswith("vowel") and observed_class.startswith("vowel"):
        return _vowel_compare(expected, observed, expected_stress)
    if expected_class == "consonant" and observed_class == "consonant":
        return _consonant_compare(expected, observed, word_final=word_final, next_token=next_token)
    return Comparison(ERROR, 1.0, "class_mismatch")
