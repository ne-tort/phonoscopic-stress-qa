"""Словарь ударений RUAccent: чтение gzip-JSON и поиск без исполнения внешнего кода.

Файлы (данные, не код):

- ``accents.json.gz`` — ``словоформа -> форма со «+» перед ударной гласной``;
  запись с несколькими «+» (сложные слова) считается многовариантной;
- ``omographs.json.gz`` — ``словоформа -> [варианты со «+»]``, ударение зависит
  от контекста;
- ``yo_words.json.gz`` — ``форма с «е» -> форма с «ё» и «+»``.

Позиция удара хранится как номер гласной буквы с нуля. Записи, где знак стоит
не перед гласной или форма не совпадает с ключом, пропускаются и считаются.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

VOWELS = "аеёиоуыэюя"
PLUS = "+"


@dataclass(frozen=True)
class AccentEntry:
    positions: tuple[int, ...]
    homograph: bool


def _positions(marked: str) -> tuple[int, ...] | None:
    """Номера гласных, перед которыми стоит «+»; None, если запись некорректна."""
    positions: list[int] = []
    ordinal = 0
    index = 0
    while index < len(marked):
        char = marked[index]
        if char == PLUS:
            if index + 1 >= len(marked) or marked[index + 1] not in VOWELS:
                return None
            positions.append(ordinal)
            ordinal += 1
            index += 2
        else:
            if char in VOWELS:
                ordinal += 1
            index += 1
    return tuple(positions)



def entries(handle: Any, chunk: int = 1 << 20) -> Iterator[tuple[str, Any]]:
    """Записи JSON-объекта из текстового потока по одной; буфер — ``chunk`` символов, весь файл не читается."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0

    def fill() -> bool:
        nonlocal buffer, position
        more = handle.read(chunk)
        if not more:
            return False
        buffer = buffer[position:] + more
        position = 0
        return True

    def space() -> None:
        nonlocal position
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n":
                position += 1
            if position < len(buffer):
                return
            if not fill():
                return

    def value() -> Any:
        nonlocal position
        while True:
            space()
            try:
                decoded, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if not fill():
                    raise
                continue
            if end >= len(buffer) and fill():
                continue  # число на границе буфера могло быть длиннее — прочитать целиком
            position = end
            return decoded

    space()
    if not buffer[position : position + 1] == "{":
        raise ValueError(f"Ожидается JSON-объект, получено {buffer[position : position + 1]!r}")
    position += 1
    while True:
        space()
        if buffer[position : position + 1] == "}":
            return
        key = value()
        space()
        if buffer[position] != ":":
            raise ValueError(f"После ключа {key!r} нет двоеточия")
        position += 1
        yield key, value()
        space()
        if buffer[position : position + 1] == ",":
            position += 1


class RuAccent:
    """Компактные таблицы: основная (одна позиция), сложные слова, омографи, ё."""

    def __init__(
        self,
        accents: dict[str, int],
        multi: dict[str, tuple[int, ...]],
        omographs: dict[str, tuple[int, ...]],
        yo_words: dict[str, int],
        stats: dict[str, int],
        yo_forms: dict[str, str] | None = None,
    ) -> None:
        self.accents = accents
        self.multi = multi
        self.omographs = omographs
        self.yo_words = yo_words
        self.stats = stats
        self.yo_forms = yo_forms or {}  # е-форма -> форма с «ё» (без знаков): «черной» -> «чёрной»

    @classmethod
    def from_dicts(
        cls,
        accents: dict[str, str],
        omographs: dict[str, list[str]],
        yo_words: dict[str, str],
    ) -> "RuAccent":
        skipped = 0
        single: dict[str, int] = {}
        multi: dict[str, tuple[int, ...]] = {}
        for word, marked in accents.items():
            positions = _positions(marked) if isinstance(marked, str) else None
            if positions is None or marked.replace(PLUS, "") != word or not positions:
                skipped += 1
            elif len(positions) == 1:
                single[word] = positions[0]
            else:
                multi[word] = positions
        homographs: dict[str, tuple[int, ...]] = {}
        for word, variants in omographs.items():
            found: set[int] = set()
            valid = isinstance(variants, list) and len(variants) >= 2
            if valid:
                for variant in variants:
                    positions = _positions(variant) if isinstance(variant, str) else None
                    if positions is None or variant.replace(PLUS, "") != word:
                        valid = False
                        break
                    found.update(positions)
            if valid:
                homographs[word] = tuple(sorted(found))
            else:
                skipped += 1
        yo: dict[str, int] = {}
        yo_forms: dict[str, str] = {}
        for word, marked in yo_words.items():
            positions = _positions(marked) if isinstance(marked, str) else None
            if positions is None or len(positions) != 1 or marked.replace(PLUS, "").replace("ё", "е") != word:
                skipped += 1
            else:
                yo[word] = positions[0]
                yo_forms[word] = marked.replace(PLUS, "")
        return cls(
            single,
            multi,
            homographs,
            yo,
            {
                "accents": len(single),
                "multi": len(multi),
                "omographs": len(homographs),
                "yo_words": len(yo),
                "skipped": skipped,
            },
            yo_forms,
        )

    @classmethod
    def load(cls, directory: str | Path) -> "RuAccent":
        def read(name: str) -> dict:
            base = Path(directory)
            for candidate in (base / f"{name}.json.gz", base / f"{name}.json"):
                if candidate.exists():
                    if candidate.suffix == ".gz":
                        with gzip.open(candidate, "rt", encoding="utf-8") as handle:
                            return json.load(handle)
                    return json.loads(candidate.read_text(encoding="utf-8"))
            raise FileNotFoundError(f"Нет файла {name}.json(.gz) в {base}")

        return cls.from_dicts(
            read("accents"),
            read("omographs"),
            read("yo_words"),
        )

    @staticmethod
    def iter_accents(directory: str | Path) -> Iterator[tuple[str, tuple[int, ...]]]:
        """Основная таблица поточно: ``словоформа -> номера ударных гласных``; весь файл в память не читается.

        Некорректные записи и записи, чья форма со знаком не совпадает с ключом, пропускаются
        (как и в :meth:`from_dicts`).
        """
        base = Path(directory)
        for candidate in (base / "accents.json.gz", base / "accents.json"):
            if candidate.exists():
                opener = gzip.open if candidate.suffix == ".gz" else open
                with opener(candidate, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
                    for word, marked in entries(handle):
                        positions = _positions(marked) if isinstance(marked, str) else None
                        if positions and marked.replace(PLUS, "") == word:
                            yield word, positions
                return
        raise FileNotFoundError(f"Нет файла accents.json(.gz) в {base}")

    @classmethod
    def subset(cls, directory: str | Path, words: Iterable[str]) -> "RuAccent":
        """Только заданные словоформы, поточно: десятки слов вместо 5 миллионов в памяти.

        Файлы читаются записями через буфер в несколько мегабайт (укладка любая — построчная
        или компактная), поэтому словарь можно собирать и рядом с процессом, занявшим почти
        всю память машины.
        """
        wanted = set(words)
        base = Path(directory)

        def selected(name: str) -> dict[str, Any]:
            for candidate in (base / f"{name}.json.gz", base / f"{name}.json"):
                if candidate.exists():
                    opener = gzip.open if candidate.suffix == ".gz" else open
                    with opener(candidate, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
                        return {key: value for key, value in entries(handle) if key in wanted}
            raise FileNotFoundError(f"Нет файла {name}.json(.gz) в {base}")

        return cls.from_dicts(selected("accents"), selected("omographs"), selected("yo_words"))

    def lookup(self, letters: str) -> AccentEntry | None:
        positions = self.omographs.get(letters)
        if positions is not None:
            return AccentEntry(positions, True)
        code = self.accents.get(letters)
        if code is not None:
            return AccentEntry((code,), False)
        positions = self.multi.get(letters)
        if positions is not None:
            return AccentEntry(positions, False)
        code = self.yo_words.get(letters)
        if code is not None:
            return AccentEntry((code,), False)
        return None
