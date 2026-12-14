"""Словари токенов: базовый аллофонный Phonoscopic, расширенный ударными гласными и буквенный.

Расширенный словарь сохраняет все базовые id (0–92, blank = 90) и добавляет ударные
варианты десяти полных гласных, а затем четырёх редуцированных — «аллофон + U+0301».
Аллофонный состав при этом не теряется: ударная «е» может остаться ``e`` или ``ɛ``
в зависимости от контекста, как её выбрала базовая модель; ударная редуцированная
``ɐ́ ə́ ɪ́ ʊ́`` сохраняет качество редукции, а не подменяется полной гласной.
Порядок добавления — сначала полные, потом редуцированные: базовые id остаются
префиксом, поэтому чекпоинты с меньшим словарём расширяются без переиндексации.

Буквенный словарь — 33 буквы + 9 ударных букв (``ё`` и так ударная) + граница слова
+ blank; на нём обучается вторая голова на истинном тексте.
"""

from __future__ import annotations

ACUTE = "\u0301"
FULL_VOWELS = "aeiouæɛɨɵʉ"  # порядок добавления ударных токенов
REDUCED_VOWELS = "ɐəɪʊ"
BASE_VOWELS = frozenset(FULL_VOWELS + REDUCED_VOWELS)
STRESSABLE_LETTERS = "аеиоуыэюя"
RUSSIAN_LETTERS = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
WORD_BOUNDARY = "|"
UNK = "[UNK]"
PAD = "[PAD]"
CANONICAL_MIN_SHARE = 0.05  # доля полной гласной среди ударных токенов буквы, ниже которой она считается ошибкой base

# Ожидаемое соответствие «ударная буква → полная гласная» до аудита; аудит даёт
# фактическую таблицу с долями, и она имеет приоритет.
DEFAULT_CANONICAL: dict[str, list[str]] = {
    "а": ["a"],
    "е": ["ɛ", "e"],
    "и": ["i"],
    "о": ["o"],
    "у": ["u"],
    "ы": ["ɨ"],
    "э": ["ɛ"],
    "ю": ["u"],
    "я": ["a"],
    "ё": ["o"],
}


def stressed(token: str) -> str:
    return token + ACUTE


def base_form(token: str) -> str:
    return token[: -len(ACUTE)] if is_stressed(token) else token


def is_stressed(token: str) -> bool:
    return token.endswith(ACUTE)


def extended_size(base_size: int, id_to_token: dict[int, str] | None = None) -> int:
    """Размер расширенного словаря: базовые + ударные полные, затем ударные редуцированные."""
    if id_to_token is None:
        return base_size + len(FULL_VOWELS) + len(REDUCED_VOWELS)
    present = set(id_to_token.values())
    return base_size + sum(1 for vowel in FULL_VOWELS if vowel in present) + sum(1 for vowel in REDUCED_VOWELS if vowel in present)


def extend_vocab(id_to_token: dict[int, str]) -> dict[int, str]:
    """Базовые id без изменений + ударные полные, затем ударные редуцированные в конце словаря.

    Порядок фиксирован: сначала :data:`FULL_VOWELS`, затем :data:`REDUCED_VOWELS`.
    Словарь «база + полные ударные» — точный префикс результата, поэтому строки
    прежней головы копируются в новую без переиндексации.
    """
    if sorted(id_to_token) != list(range(len(id_to_token))):
        raise ValueError("Базовые id не образуют 0..N-1")
    extended = dict(id_to_token)
    present = set(id_to_token.values())
    for vowel in FULL_VOWELS + REDUCED_VOWELS:
        if vowel in present:
            extended[len(extended)] = stressed(vowel)
    return extended


def token_ids(id_to_token: dict[int, str]) -> dict[str, int]:
    """Обратная карта токен → id; повтор токена в словаре — ошибка."""
    mapping: dict[str, int] = {}
    for index, token in id_to_token.items():
        if token in mapping:
            raise ValueError(f"Токен {token!r} встречается дважды: {mapping[token]} и {index}")
        mapping[token] = index
    return mapping


def stressed_id(base_token: str, id_map: dict[str, int]) -> int | None:
    """id ударного токена для базовой гласной (полной или редуцированной); None для согласных и старых словарей."""
    if base_token not in BASE_VOWELS:
        return None
    return id_map.get(stressed(base_token))


def letter_vocab() -> dict[int, str]:
    tokens = list(RUSSIAN_LETTERS) + [letter + ACUTE for letter in STRESSABLE_LETTERS] + [WORD_BOUNDARY, PAD]
    return dict(enumerate(tokens))


def letter_blank_id() -> int:
    return len(RUSSIAN_LETTERS) + len(STRESSABLE_LETTERS) + 1


def canonical_table(raw: dict[str, dict[str, int]], min_share: float = CANONICAL_MIN_SHARE) -> dict[str, list[str]]:
    """Из счётчиков аудита «буква → токен при ударении» — полные гласные с долей не ниже ``min_share``.

    Частый второй аллофон (``ɛ`` у «е», ``æ`` у «я») остаётся допустимым ударным
    токеном; редкие замены считаются ошибкой базовой модели и в цели исправляются
    модальным токеном буквы. Внутри таблицы — по убыванию частоты.
    """
    table: dict[str, list[str]] = {}
    for letter, counts in raw.items():
        if letter not in STRESSABLE_LETTERS + "ё":
            raise ValueError(f"Не гласная буква {letter!r}")
        total = sum(int(count) for count in counts.values())
        full = [(token, int(count)) for token, count in counts.items() if token in FULL_VOWELS and int(count) >= min_share * total]
        if not full:
            raise ValueError(f"Для ударной «{letter}» нет ни одной полной гласной")
        table[letter] = [token for token, _ in sorted(full, key=lambda pair: (-pair[1], FULL_VOWELS.index(pair[0])))]
    return table


def load_canonical(path) -> dict[str, list[str]]:  # noqa: ANN001 - pathlib.Path или str
    """Прочитать таблицу из отчёта аудита (поле ``canonical``); без файла — ожидаемая.

    Таблица обязана быть определена для всех десяти гласных букв — без этого
    телефонная цель не собирается.
    """
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return DEFAULT_CANONICAL
    report = json.loads(path.read_text(encoding="utf-8"))
    if "canonical" not in report:
        raise ValueError(f"В {path} нет поля canonical")
    table = canonical_table(report["canonical"])
    missing = [letter for letter in STRESSABLE_LETTERS + "ё" if letter not in table]
    if missing:
        raise ValueError(f"В таблице из {path} нет гласных: {''.join(missing)}")
    return table
