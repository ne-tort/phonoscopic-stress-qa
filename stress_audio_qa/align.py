"""Выравнивание гласных текста на гласные вывода base (динамическое программирование).

Точное равенство числа гласных — неверный критерий: в реальной речи безударные
гласные редуцируются до нуля («чу́вством» → ``tɕus̪t̪vm``), а base изредка вставляет
лишнюю редукцию. Поэтому гласные текста выравниваются на гласные вывода с ценами
совпадения из эмпирических таблиц аудита, удалением и вставкой.

Одних гласных мало: соседние слоги часто выходят одним токеном (``ɨ ɨ ɨ`` для
«-ды́ был же́-»), и путь «сдвинуть ударную на соседний токен, а соседнюю гласную
удалить и вставить» стоит почти столько же. Согласные base различают эти случаи
однозначно (``b ɨ ɫ`` против ``ʐ ɨ n̪``), поэтому совпадение соседних согласных
букв текста с соседними токенами base меняет цену пары. Поправка калибрована на
репликах с равным числом гласных (пары 1:1), по ударным гласным многосложных слов:

======================================  =========  ==========
соседние согласные                     верная пара  сдвиг на соседнюю гласную
======================================  =========  ==========
обе совпали                                 77–80 %   5 %
одна                                       10–12 %    13–14 %
ни одной                                    8–13 %    80–82 %
======================================  =========  ==========

Одна совпавшая согласная ничего не говорит, две — сильное свидетельство, ноль —
сильное свидетельство против. Пара, которой нет в таблицах (реже 1 %), считается
невозможной, если только обе соседние согласные не на своих местах: тогда это
ошибка base в качестве гласной, а позиция ударения известна.

Для каждой гласной известно, однозначно ли её выравнивание: перебираются все пути
с ценой не хуже ``лучшей + delta``. Ударная гласная помечается в цели только при
однозначном выравнивании; иначе реплика исключается с названной причиной.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from stress_audio_qa.inventory import BASE_VOWELS, PAD, REDUCED_VOWELS, UNK, WORD_BOUNDARY

SMOOTHING = 0.5
TOKEN_COUNT = 14  # полных и редуцированных гласных в словаре base
MISMATCH = 2.0  # пара реже 1% или её нет в таблицах — стоит дороже удаления ударной гласной
MIN_SHARE = 0.01
MIN_COUNT = 5
ZERO_REDUCTION_LETTERS = frozenset("оаеия")  # безударные, часто пропадают совсем
EPSILON = 1e-9

NOTHING = "∅"  # псевдобуква: перед гласной нет согласной (столкновение гласных, край реплики)
NON_CONSONANTS = frozenset(BASE_VOWELS) | {WORD_BOUNDARY, UNK, PAD, "<s>", "</s>"}
# Буква → семейства согласных base (без палатализации и долготы), которыми она бывает.
CONSONANT_FAMILIES = {
    "б": ("b",), "в": ("v",), "г": ("ɡ", "ɣ", "ɟ"), "д": ("d",), "ж": ("ʐ", "ʑ"), "з": ("z", "ʑ"),
    "й": ("j",), "к": ("k", "c"), "л": ("ɫ", "ʎ"), "м": ("m",), "н": ("n", "ɲ"), "п": ("p",),
    "р": ("r",), "с": ("s", "ɕ"), "т": ("t",), "ф": ("f",), "х": ("x", "ç"), "ц": ("ts",),
    "ч": ("tɕ",), "ш": ("ʂ",), "щ": ("ɕ", "ʂ"),
}


def family(token: str) -> str:
    """Согласный без диакритик, палатализации и долготы: ``bʲː`` → ``b``, ``t̪s̪`` → ``ts``."""
    return "".join(char for char in token if char.isalpha() and unicodedata.category(char) != "Lm")


def agrees(letters: frozenset[str], token: str | None) -> bool:
    """Допустимые буквы текста и соседний токен base (None — не согласная) описывают один звук."""
    if letters == {NOTHING}:
        return token is None
    if token is None:
        return NOTHING in letters
    if token == "j":
        return "й" in letters or NOTHING in letters
    own = family(token)
    return any(own in CONSONANT_FAMILIES[letter] for letter in letters if letter != NOTHING)


def consonant_neighbor(token: str | None) -> str | None:
    """Соседний токен, если это согласная; иначе None (гласная, граница, служебный токен, край)."""
    return None if token is None or token in NON_CONSONANTS else token


@dataclass(frozen=True)
class CostModel:
    """Цены совпадения — из таблиц аудита «буква → токен» раздельно для ударных и безударных."""

    stressed: dict[str, dict[str, int]]
    unstressed: dict[str, dict[str, int]]
    delta: float = 0.35
    anchor_cost: tuple = (0.35, -0.05, -0.55)  # поправка по числу совпавших соседних согласных: 0, 1, 2

    def match_cost(self, vowel, token: str) -> float:
        """Доля пары в таблице → цена; редкая и невиданная пара — явное несовпадение."""
        table = self.stressed if vowel.stressed else self.unstressed
        counts = table.get(vowel.letter, {})
        total = sum(counts.values())
        count = counts.get(token, 0)
        share = (count + SMOOTHING) / (total + SMOOTHING * TOKEN_COUNT)
        if count < MIN_COUNT or share < MIN_SHARE:
            return MISMATCH
        return 1.0 - share

    def agreements(self, context: tuple, neighbors: tuple) -> int:
        """Сколько соседних согласных base подходят к буквам текста (0, 1, 2)."""
        return sum(agrees(letters, neighbor) for letters, neighbor in zip(context, neighbors))

    def anchored_cost(self, vowel, token: str, context: tuple, neighbors: tuple) -> float:
        """Цена пары с учётом соседних согласных: ``neighbors`` — токены base слева и справа."""
        return self.match_cost(vowel, token) + self.anchor_cost[self.agreements(context, neighbors)]

    def deletion_cost(self, vowel) -> float:
        if vowel.stressed:
            return 1.2
        return 0.35 if vowel.letter in ZERO_REDUCTION_LETTERS else 0.6

    def insertion_cost(self, token: str) -> float:
        return 0.5 if token in REDUCED_VOWELS else 0.9

    @classmethod
    def from_report(cls, report: dict) -> "CostModel":
        """Таблицы из отчёта base_audit.py (поле ``tables`` — сводные по корпусам)."""
        tables = report["tables"]
        return cls(
            {letter: dict(counts) for letter, counts in tables["stressed"].items()},
            {letter: dict(counts) for letter, counts in tables["unstressed"].items()},
        )


@dataclass(frozen=True)
class VowelAlignment:
    pairs: tuple[int | None, ...]  # текстовая гласная → индекс базовой гласной; None — base её не выдала
    cost: float
    ambiguous: frozenset[int]  # гласные с неоднозначным выравниванием (в т.ч. «а выдана ли вообще»)
    inserted: tuple[int, ...]  # базовые гласные без пары

    @property
    def leading_deletions(self) -> int:
        return _run_of_none(self.pairs, from_start=True)

    @property
    def trailing_deletions(self) -> int:
        return _run_of_none(self.pairs, from_start=False)


def _run_of_none(pairs: tuple[int | None, ...], from_start: bool) -> int:
    sequence = pairs if from_start else pairs[::-1]
    count = 0
    for pair in sequence:
        if pair is not None:
            break
        count += 1
    return count


def align_vowels(text_vowels: list, base_vowel_tokens: list[str], costs: CostModel, contexts: list | None = None, neighbors: list | None = None) -> VowelAlignment:
    """Монотонное выравнивание с минимальной ценой и проверкой устойчивости каждой пары.

    ``contexts[i]`` — допустимые согласные буквы слева и справа от гласной текста,
    ``neighbors[j]`` — токены base слева и справа от базовой гласной; без них цены
    считаются только по гласным.
    """
    n, m = len(text_vowels), len(base_vowel_tokens)
    infinity = float("inf")
    bare = [[costs.match_cost(vowel, token) for token in base_vowel_tokens] for vowel in text_vowels]
    if contexts is None or neighbors is None:
        match = bare
    else:
        match = [
            [cost + costs.anchor_cost[costs.agreements(contexts[i], neighbors[j])] for j, cost in enumerate(row)]
            for i, row in enumerate(bare)
        ]
    deletion = [costs.deletion_cost(vowel) for vowel in text_vowels]
    insertion = [costs.insertion_cost(token) for token in base_vowel_tokens]

    def well_anchored(i: int, j: int) -> bool:
        return contexts is not None and neighbors is not None and costs.agreements(contexts[i], neighbors[j]) == 2

    forward = [[infinity] * (m + 1) for _ in range(n + 1)]
    forward[0][0] = 0.0
    for j in range(1, m + 1):
        forward[0][j] = forward[0][j - 1] + insertion[j - 1]
    for i in range(1, n + 1):
        forward[i][0] = forward[i - 1][0] + deletion[i - 1]
        for j in range(1, m + 1):
            forward[i][j] = min(
                forward[i - 1][j - 1] + match[i - 1][j - 1],
                forward[i - 1][j] + deletion[i - 1],
                forward[i][j - 1] + insertion[j - 1],
            )
    backward = [[infinity] * (m + 1) for _ in range(n + 1)]
    backward[n][m] = 0.0
    for j in range(m - 1, -1, -1):
        backward[n][j] = backward[n][j + 1] + insertion[j]
    for i in range(n - 1, -1, -1):
        backward[i][m] = backward[i + 1][m] + deletion[i]
        for j in range(m - 1, -1, -1):
            backward[i][j] = min(
                backward[i + 1][j + 1] + match[i][j],
                backward[i + 1][j] + deletion[i],
                backward[i][j + 1] + insertion[j],
            )
    best = forward[n][m]

    pairs: list[int | None] = [None] * n
    inserted: list[int] = []
    i, j = n, m
    while i or j:
        # При равенстве цен путь детерминирован: совпадение, затем удаление, затем вставка.
        if i and j and abs(forward[i][j] - forward[i - 1][j - 1] - match[i - 1][j - 1]) <= EPSILON:
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif i and abs(forward[i][j] - forward[i - 1][j] - deletion[i - 1]) <= EPSILON:
            i -= 1
        else:
            inserted.append(j - 1)
            j -= 1

    near = best + costs.delta
    ambiguous: set[int] = set()
    for i in range(n):
        partners = {j for j in range(m) if forward[i][j] + match[i][j] + backward[i + 1][j + 1] <= near + EPSILON}
        may_be_deleted = any(forward[i][j] + deletion[i] + backward[i + 1][j] <= near + EPSILON for j in range(m + 1))
        # Пара, которой нет в таблицах, не становится надёжной от того, что оказалась в лучшем пути:
        # нужно, чтобы обе соседние согласные совпали.
        impossible = pairs[i] is not None and bare[i][pairs[i]] >= MISMATCH and not well_anchored(i, pairs[i])
        if impossible or len(partners) > 1 or (pairs[i] is not None and may_be_deleted) or (pairs[i] is None and partners):
            ambiguous.add(i)
    return VowelAlignment(tuple(pairs), best, frozenset(ambiguous), tuple(sorted(inserted)))
