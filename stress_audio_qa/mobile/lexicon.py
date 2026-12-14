"""Лексикон произношения: слово + позиция ударения → последовательность телефонов.

Ожидаемое произношение берётся из train-целей учителя. Цель
разбивается на слова по буквенной разметке (граница ``|``), а гласные служат
якорями: их выравнивание на гласные выхода учителя уже откалибровано
(:func:`align.align_vowels`). Участки между якорями (согласные, ь/ъ, границы
слов) выравниваются маленьким edit-DP «буквы ↔ телефоны».

Ключ — ``(слово, номер ударной гласной)``; ``-1`` — ударение неизвестно
(односложное без метки). Варианты произношения копятся с частотами, при
загрузке выбирается самый частый. Слово нормализуется: нижний регистр,
``ё → е``; ударение остаётся номером гласной, а не позицией акута.

OOV — честный ``UNKNOWN``: выдумывать произношение по буквам нельзя.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from stress_audio_qa import align, inventory, labels
from stress_audio_qa.align import MISMATCH, align_vowels
from stress_audio_qa.text_stress import ACUTE, VOWELS, ResolvedText, ResolvedWord, parse_text
from stress_audio_qa.labels import TextVowel

SPECIAL_PHONES = frozenset(("[PAD]", "[UNK]", "|", "<s>", "</s>", "spn"))
CONSONANT_SKIP = 0.7
SPECIAL_MATCH = 3.0

# Односложные служебные слова, которые в потоке речи обычно безударны
# (проклитики и энклитики). Ключ лексикона для них всё равно однозначен
# (единственная гласная), но признак «ударная гласная» в ожидании не ставится:
# иначе нормативная редукция «из» → [ɪs]/[əs] считалась бы ошибкой ударения.
# Если в тексте метка есть явно, она сильнее списка.
CLITICS = frozenset((
    "в", "во", "из", "от", "о", "об", "на", "за", "по", "до", "к", "ко",
    "с", "со", "у", "при", "про", "без", "над", "под", "для", "сквозь",
    "и", "а", "но", "не", "ни", "же", "ли", "бы", "то", "что", "как",
))


@dataclass(frozen=True)
class WordPhones:
    """Одно слово, размеченное по телефонам учителя."""

    word: str
    stress: int
    phones: tuple[str, ...]
    stressed: int  # индекс ударного телефона или -1


@dataclass(frozen=True)
class Entry:
    word: str
    stress: int
    phones: tuple[str, ...]
    stressed: int
    count: int


class PronunciationLexicon:
    """Загруженный лексикон с мажоритарным вариантом на каждый ключ."""

    def __init__(self, entries: Iterable[Entry]) -> None:
        best: dict[tuple[str, int], Entry] = {}
        for entry in entries:
            key = (entry.word, entry.stress)
            if key not in best or (entry.count, entry.phones) > (best[key].count, best[key].phones):
                best[key] = entry
        self.entries = best
        self.by_word: dict[str, list[Entry]] = {}
        for entry in best.values():
            self.by_word.setdefault(entry.word, []).append(entry)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, path: str | Path) -> "PronunciationLexicon":
        entries = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    raw = json.loads(line)
                    entries.append(Entry(
                        word=str(raw["word"]),
                        stress=int(raw["stress"]),
                        phones=tuple(str(token) for token in raw["phones"]),
                        stressed=int(raw["stressed"]),
                        count=int(raw.get("count", 1)),
                    ))
        return cls(entries)

    @classmethod
    def from_counts(cls, counts: Counter[tuple[str, int, tuple[str, ...], int]]) -> "PronunciationLexicon":
        return cls(
            Entry(word=word, stress=stress, phones=phones, stressed=stressed, count=count)
            for (word, stress, phones, stressed), count in counts.items()
        )

    def lookup(
        self,
        word: str,
        stress: int | None = None,
        *,
        dominant: bool = False,
    ) -> Entry | None:
        """Найти слово; без ударения — только если позиция однозначна.

        ``stress`` из текста может не совпасть с ключом лексикона: слова из
        CV-корпуса хранятся без метки (``-1``), а в проверяемом тексте
        ударение проставлено. Тогда для слова с единственным вариантом возвращается
        копия с запрошенным ударением — телефоны те же, а признак ударной
        гласной выставляется по тексту. Это не догадка о произношении:
        последовательность телефонов по-прежнему словарная.

        ``dominant`` разрешает неоднозначное слово без метки, если самый
        частый вариант подавляет второй (``count ≥ 3`` и ``≥ 3×`` второго):
        например, «его» — 2 841 против 1 мусорного выравнивания. При близких
        вариантах (омограф «замок») по-прежнему ``None``.
        """
        normalized = normalize_word(word)
        if not normalized:
            return None
        candidates = self.by_word.get(normalized, [])
        if stress is not None:
            stress = int(stress)
            exact = self.entries.get((normalized, stress))
            if exact is not None:
                return exact
            if not candidates:
                return None
            matching = [
                entry for entry in candidates
                if entry_stressed_ordinal(entry) == stress
            ]
            if len(matching) == 1:
                return matching[0]
            ranked = sorted(candidates, key=lambda entry: (-entry.count, entry.word))
            if len(candidates) == 1:
                top = ranked[0]
            elif ranked[0].count >= 3 and ranked[0].count >= 3 * max(1, ranked[1].count):
                top = ranked[0]
            else:
                return None
            if stress < vowel_count(top.phones):
                return replace(top, stress=stress, stressed=-1)
            return None
        if len(candidates) == 1:
            return candidates[0]
        if dominant and candidates:
            ranked = sorted(candidates, key=lambda entry: (-entry.count, entry.word))
            top, second = ranked[0], ranked[1]
            if top.count >= 3 and top.count >= 3 * max(1, second.count):
                return top
        return None

    def to_jsonl(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in sorted(self.entries.values(), key=lambda item: (item.word, item.stress)):
                handle.write(json.dumps({
                    "word": entry.word,
                    "stress": entry.stress,
                    "phones": list(entry.phones),
                    "stressed": entry.stressed,
                    "count": entry.count,
                }, ensure_ascii=False) + "\n")


def normalize_word(word: str) -> str:
    """Нижний регистр, ``ё → е``, только русские буквы; акут отбрасывается."""
    value = unicodedata.normalize("NFC", word).lower().replace("ё", "е")
    return "".join(char for char in value if char in inventory.RUSSIAN_LETTERS and char != "ё")


def vowel_count(phones: Sequence[str]) -> int:
    """Число гласных в телефонной последовательности."""
    return sum(1 for token in phones if token in inventory.BASE_VOWELS)


def entry_stressed_ordinal(entry: Entry) -> int | None:
    """Номер ударной гласной по позиции ударного телефона; ``None``, если нет."""
    if entry.stressed < 0 or entry.stressed >= len(entry.phones):
        return None
    ordinal = 0
    for index, token in enumerate(entry.phones):
        if token not in inventory.BASE_VOWELS:
            continue
        if index == entry.stressed:
            return ordinal
        ordinal += 1
    return None


# Редкий вариант произношения собран из одного-двух выравниваний учителя.
# Сдвиг границы слова на один-два телефона добавляет хвост соседа и теряет
# начало слова: «проверяющий» → ``v ɨ vʲ ɪ …`` (потеряны ``p r ɐ``),
# «размером» → ``… r ə f ɪ z̪`` (лишний хвост), «эй» → ``ɪ`` вместо ``e j``.
# Такой вход нельзя считать эталоном: при структурном расхождении с G2P он
# заменяется G2P-оценкой и оценивается мягко (``source="g2p"``), как OOV.
RARE_ENTRY_MAX_COUNT = 2
RARE_ENTRY_DIVERGENCE = 0.30


def _consonant_skeleton(tokens: Sequence[str]) -> list[str]:
    """Согласные цепочки без гласных: редукция не должна влиять на проверку."""
    from stress_audio_qa.mobile import variants

    return [token for token in tokens if variants.token_class(token) == "consonant"]


def _vowel_count(tokens: Sequence[str]) -> int:
    from stress_audio_qa.mobile import variants

    return sum(1 for token in tokens if variants.token_class(token).startswith("vowel"))


def structural_divergence(expected: Sequence[str], canonical: Sequence[str]) -> float:
    """Структурное расхождение словарной и G2P-цепочек, 0…1.

    Сравниваются только согласные: G2P не моделирует редукцию гласных, а
    ударение в словарном входе может быть неизвестно. Замена/вставка/пропуск
    согласного стоит 1, различия палатализации и оглушения — 0,25. Потеря
    двух и более гласных — тоже сильный признак испорченной границы слова.
    """
    from stress_audio_qa.mobile import variants

    left = _consonant_skeleton(expected)
    right = _consonant_skeleton(canonical)
    rows = list(range(len(right) + 1))
    for i in range(1, len(left) + 1):
        current = [i] + [0] * len(right)
        for j in range(1, len(right) + 1):
            cost = variants.compare(left[i - 1], right[j - 1]).cost
            current[j] = min(
                rows[j] + 1.0,
                current[j - 1] + 1.0,
                rows[j - 1] + cost,
            )
        rows = current
    distance = rows[-1] / max(1, len(left), len(right))
    if abs(_vowel_count(expected) - _vowel_count(canonical)) >= 2:
        distance = max(distance, 0.5)
    return distance


def has_explicit_stress(word) -> bool:  # noqa: ANN001 - text_stress.Word
    """Есть ли в тексте явная метка ударения (акут/``+``) или ``ё``."""
    if "ё" in word.letters:
        return True
    marks = getattr(word, "marks", None)
    if marks is None:
        marks = getattr(word, "stress", None)
    return bool(marks) and any(marks)


def word_stress(word) -> int:  # noqa: ANN001 - text_stress.Word
    """Номер ударной гласной в слове; ``ё`` ударна всегда, иначе — метка.

    У односложного слова позиция однозначна и без метки: единственная гласная
    ударна, поэтому возвращается 0, а не -1.
    """
    vowels = [letter for letter in word.letters if letter in VOWELS]
    if len(vowels) == 1:
        return 0
    # ``text_stress.Word`` хранит метки в ``marks``, ``ResolvedWord`` — в ``stress``;
    # в обоих случаях метки идут по гласным, а не по буквам.
    marks = getattr(word, "marks", None)
    if marks is None:
        marks = word.stress
    marks = tuple(marks)
    ordinal = 0
    for letter in word.letters:
        if letter not in VOWELS:
            continue
        marked = ordinal < len(marks) and bool(marks[ordinal])
        if letter == "ё" or marked:
            return ordinal
        ordinal += 1
    return -1


def resolved_from_letters(tokens: Sequence[str]) -> ResolvedText:
    """Собрать ResolvedText из буквенной цели: ``|`` — граница слова, акут — ударение."""
    words: list[ResolvedWord] = []
    letters: list[str] = []
    stress: list[bool] = []
    for token in tokens:
        if token == inventory.WORD_BOUNDARY:
            if letters:
                words.append(ResolvedWord("".join(letters), tuple(stress), "corpus" if any(stress) else "unmarked"))
            letters, stress = [], []
            continue
        marked = token.endswith(ACUTE)
        base = token[:-len(ACUTE)] if marked else token
        if base not in inventory.RUSSIAN_LETTERS:
            raise ValueError(f"Не буква в буквенной цели: {token!r}")
        letters.append(base)
        if base in VOWELS:
            stress.append(marked or base == "ё")
    if letters:
        words.append(ResolvedWord("".join(letters), tuple(stress), "corpus" if any(stress) else "unmarked"))
    return ResolvedText(tuple(words), "ok", (), True)


def segment_utterance(
    letter_ids: Sequence[int],
    phone_ids: Sequence[int],
    *,
    letter_id_to_token: dict[int, str],
    phone_id_to_token: dict[int, str],
    costs: align.CostModel,
) -> list[WordPhones]:
    """Разбить телефонную цель учителя на слова по буквенной разметке.

    Возвращает только слова с непустым произношением; OOV/пустые слова
    отсутствуют. Ошибка разметки — пустой список, а не выдуманные телефоны.
    """
    tokens = [letter_id_to_token[int(index)] for index in letter_ids]
    phones = [phone_id_to_token[int(index)] for index in phone_ids]
    if any(token in SPECIAL_PHONES for token in phones):
        phones = [token for token in phones if token not in SPECIAL_PHONES]
    if not tokens or not phones:
        return []
    try:
        resolved = resolved_from_letters(tokens)
    except ValueError:
        return []
    words = resolved.words
    if not words:
        return []

    word_of_letter: list[int] = []
    word_index = 0
    for token in tokens:
        if token == inventory.WORD_BOUNDARY:
            word_of_letter.append(-1)
            word_index += 1
        else:
            word_of_letter.append(word_index)
    if word_index != len(words) - 1:
        return []

    base_phones = [inventory.base_form(token) for token in phones]
    vowel_letters: list[int] = []
    stress_letter: dict[int, int] = {}
    stress_ordinal: dict[int, int] = {}
    for index, token in enumerate(tokens):
        if token == inventory.WORD_BOUNDARY:
            continue
        base = token[:-len(ACUTE)] if token.endswith(ACUTE) else token
        if base not in VOWELS:
            continue
        vowel_letters.append(index)
        word = word_of_letter[index]
        ordinal = stress_ordinal.get(word, 0)
        if (token.endswith(ACUTE) or base == "ё") and word not in stress_letter:
            stress_letter[word] = index
        stress_ordinal[word] = ordinal + 1
    vowels = labels.text_vowels(resolved)
    if len(vowels) != len(vowel_letters):
        return []
    positions = labels.vowel_positions(base_phones)
    if not positions:
        return []
    try:
        alignment = align_vowels(
            vowels,
            [base_phones[position] for position in positions],
            costs,
            labels.vowel_context(resolved),
            labels.vowel_neighbors(base_phones),
        )
    except (ValueError, KeyError):
        return []

    anchors = [
        (vowel_letters[vowel], positions[pair])
        for vowel, pair in enumerate(alignment.pairs)
        if pair is not None
    ]
    if not anchors:
        return []

    assigned: list[list[int]] = [[] for _ in words]
    sources: list[int | None] = [None] * len(phones)

    def add(phone: int, word: int, source: int | None) -> None:
        if 0 <= word < len(words) and phones[phone] not in SPECIAL_PHONES:
            assigned[word].append(phone)
            sources[phone] = source

    for letter, phone in anchors:
        add(phone, word_of_letter[letter], letter)

    edges = [(-1, -1)] + list(anchors) + [(len(tokens), len(phones))]
    for (left_letter, left_phone), (right_letter, right_phone) in zip(edges, edges[1:]):
        segment_letters = list(range(left_letter + 1, right_letter))
        segment_phones = list(range(left_phone + 1, right_phone))
        if not segment_letters and not segment_phones:
            continue
        fallback = word_of_letter[right_letter] if right_letter < len(tokens) else word_of_letter[left_letter]
        for phone, letter, insertion in _align_segment(segment_letters, segment_phones, tokens, base_phones, word_of_letter, costs):
            if letter is not None:
                add(phone, word_of_letter[letter], letter)
            else:
                word = _insertion_word(word_of_letter, segment_letters, insertion)
                add(phone, word if word >= 0 else fallback, None)

    result: list[WordPhones] = []
    for word, indices in enumerate(assigned):
        if not indices:
            continue
        ordered = sorted(set(indices))
        word_letters = words[word].letters
        if not word_letters:
            continue
        stress = next((position for position, flag in enumerate(words[word].stress) if flag), -1)
        if stress < 0 and sum(1 for letter in word_letters if letter in VOWELS) == 1:
            # Односложное слово ударно на единственной гласной и без метки:
            # один канонический ключ вместо двух вариантов (-1 и 0).
            stress = 0
        stressed_letter = stress_letter.get(word)
        stressed = -1
        for position, phone in enumerate(ordered):
            if stressed_letter is not None and sources[phone] == stressed_letter:
                stressed = position
                break
        if stressed < 0:
            marked = [position for position, phone in enumerate(ordered) if inventory.is_stressed(phones[phone])]
            if len(marked) == 1:
                stressed = marked[0]
        result.append(WordPhones(
            word=normalize_word(word_letters),
            stress=stress,
            phones=tuple(inventory.base_form(phones[phone]) for phone in ordered),
            stressed=stressed,
        ))
    return [item for item in result if item.word]


def _align_segment(
    letters: Sequence[int],
    phones: Sequence[int],
    tokens: Sequence[str],
    base_phones: Sequence[str],
    word_of_letter: Sequence[int],
    costs: align.CostModel,
) -> list[tuple[int, int | None, int]]:
    """Edit-DP участка: вернуть (индекс телефона, индекс буквы | None, позиция вставки)."""
    n, m = len(letters), len(phones)
    if n == 0:
        return [(phone, None, 0) for phone in phones]
    if m == 0:
        return []
    infinity = float("inf")
    dp = [[infinity] * (m + 1) for _ in range(n + 1)]
    choice = [[""] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best = infinity
            operation = ""
            if i and j:
                best = dp[i - 1][j - 1] + _match_cost(tokens[letters[i - 1]], base_phones[phones[j - 1]], costs)
                operation = "M"
            if i:
                candidate = dp[i - 1][j] + _delete_cost(tokens[letters[i - 1]], costs)
                if candidate < best:
                    best, operation = candidate, "D"
            if j:
                candidate = dp[i][j - 1] + _insert_cost(base_phones[phones[j - 1]], costs)
                if candidate < best:
                    best, operation = candidate, "I"
            dp[i][j] = best
            choice[i][j] = operation

    result: list[tuple[int, int | None, int]] = []
    i, j = n, m
    while i or j:
        operation = choice[i][j]
        if operation == "M":
            result.append((phones[j - 1], letters[i - 1], 0))
            i, j = i - 1, j - 1
        elif operation == "D":
            i -= 1
        else:
            result.append((phones[j - 1], None, i))
            j -= 1
    result.reverse()
    return result


def _match_cost(token: str, phone: str, costs: align.CostModel) -> float:
    marked = token.endswith(ACUTE)
    base = token[:-len(ACUTE)] if marked else token
    if base == inventory.WORD_BOUNDARY or base in ("ь", "ъ"):
        return SPECIAL_MATCH
    if phone in SPECIAL_PHONES:
        return SPECIAL_MATCH
    if base in VOWELS:
        if phone not in inventory.BASE_VOWELS:
            return MISMATCH
        vowel = TextVowel(base, marked or base == "ё", 1, "corpus" if marked else "unmarked")
        return costs.match_cost(vowel, phone)
    families = align.CONSONANT_FAMILIES.get(base)
    if families is None:
        return SPECIAL_MATCH
    return 0.05 if align.family(phone) in families else MISMATCH


def _delete_cost(token: str, costs: align.CostModel) -> float:
    marked = token.endswith(ACUTE)
    base = token[:-len(ACUTE)] if marked else token
    if base == inventory.WORD_BOUNDARY or base in ("ь", "ъ"):
        return 0.0
    if base in VOWELS:
        return costs.deletion_cost(TextVowel(base, marked or base == "ё", 1, "corpus" if marked else "unmarked"))
    return CONSONANT_SKIP


def _insert_cost(phone: str, costs: align.CostModel) -> float:
    if phone in SPECIAL_PHONES:
        return 0.0
    if phone in inventory.BASE_VOWELS:
        return costs.insertion_cost(phone)
    return 0.9


def _insertion_word(word_of_letter: Sequence[int], letters: Sequence[int], position: int) -> int:
    """Слово для телефона без буквы: сначала следующая буква, иначе предыдущая."""
    if position < len(letters):
        word = word_of_letter[letters[position]]
        if word >= 0:
            return word
    for index in range(position - 1, -1, -1):
        word = word_of_letter[letters[index]]
        if word >= 0:
            return word
    for index in range(position, len(letters)):
        word = word_of_letter[letters[index]]
        if word >= 0:
            return word
    return -1


def expected_phones(
    entry: Entry,
    token_to_id: dict[str, int],
    *,
    stress_override: int | None = None,
    stress_explicit: bool = False,
    estimated: bool = False,
):
    """Entry → список ExpectedPhone; None, если словарь модели не знает телефон.

    Ударный телефон восстанавливается по номеру гласной, если при разбиении
    цели он не был найден (``stressed = -1``): позиция ударения в ключе важнее
    конкретного teacher-токена. Неизвестная позиция (``stress = -1``) оставляет
    все гласные с ``stress = -1`` — ударение тогда не оценивается.

    ``stress_override``: ``-1`` — не ставить признак ударения (клитики),
    ``≥0`` — ударение из текста сильнее словарного ключа. Телефоны при этом
    остаются словарными.
    """
    from stress_audio_qa.mobile.assessment import ExpectedPhone

    ids = [token_to_id.get(token) for token in entry.phones]
    if any(index is None for index in ids):
        return None
    vowels = [index for index, token in enumerate(entry.phones) if token in inventory.BASE_VOWELS]
    effective = entry.stress if stress_override is None else int(stress_override)
    if stress_override is not None and not 0 <= effective < len(vowels) and effective != -1:
        return None
    stressed = entry.stressed
    if stress_override is not None and entry_stressed_ordinal(entry) != effective:
        # Словарный ударный телефон относится к другому ударению: позицию
        # берём из номера гласной, а не из teacher-выравнивания.
        stressed = -1
    if stressed < 0 and 0 <= effective < len(vowels):
        stressed = vowels[effective]
    result = []
    for index, (token, token_id) in enumerate(zip(entry.phones, ids)):
        stress = -1
        if token in inventory.BASE_VOWELS:
            if effective >= 0:
                stress = 1 if index == stressed else 0
        result.append(ExpectedPhone(
            token=token,
            token_id=int(token_id),
            word=0,
            stress=stress,
            word_final=index + 1 == len(entry.phones),
            next_token=entry.phones[index + 1] if index + 1 < len(entry.phones) else None,
            stress_explicit=stress_explicit,
            estimated=estimated,
        ))
    return result


def text_to_expected(
    text: str,
    lexicon: PronunciationLexicon,
    token_to_id: dict[str, int],
    *,
    oov_g2p: bool = False,
):
    """Текст → ожидаемые телефоны, слова и индексы OOV-слов.

    ``oov_g2p`` включает rule-based G2P-фолбэк для слов, которых нет в
    лексиконе. Такие слова не попадают в ``unknown``, но помечаются
    ``ExpectedWord.source == "g2p"`` и оцениваются мягче (см. assessment).
    """
    phones, words, unknown, _ = text_to_expected_ex(
        text, lexicon, token_to_id, oov_g2p=oov_g2p,
    )
    return phones, words, unknown


def text_to_expected_ex(
    text: str,
    lexicon: PronunciationLexicon,
    token_to_id: dict[str, int],
    *,
    oov_g2p: bool = False,
):
    """Как :func:`text_to_expected`, но возвращает и индексы G2P-слов.

    Ударение берётся из текста (``+``/акут/``ё``). Слово без метки ищется
    по однозначному варианту; при сильном доминировании частот — по нему
    (омограф с мусорным вторым вариантом не должен становиться OOV).
    Односложные служебные слова не получают признак ударения: их редукция
    нормативна. Явная метка в тексте сильнее обоих правил.
    """
    from stress_audio_qa.mobile.assessment import ExpectedPhone, ExpectedWord

    phones: list[ExpectedPhone] = []
    words: list[ExpectedWord] = []
    unknown: list[int] = []
    g2p: list[int] = []
    for word in parse_text(text):
        display = word.letters
        if word.foreign:
            unknown.append(len(words))
            words.append(ExpectedWord(display, len(phones), len(phones)))
            continue
        stress = word_stress(word)
        has_vowels = any(letter in VOWELS for letter in word.letters)
        explicit = has_explicit_stress(word)
        override: int | None = None
        source = "lexicon"
        if not has_vowels:
            entry = lexicon.lookup(display, dominant=True)
        elif explicit:
            # Метка из текста: при рассогласовании с ключом (CV-слова без
            # ударения) lookup вернёт словарный вариант с этим ударением.
            entry = lexicon.lookup(display, stress)
        elif normalize_word(display) in CLITICS:
            entry = lexicon.lookup(display, dominant=True)
            override = -1
        else:
            # Без метки у многосложного слова позиция неизвестна: ищем только
            # однозначный или статистически доминирующий вариант.
            entry = lexicon.lookup(display, dominant=True)
        # Односложное слово ударно всегда; у многосложного без метки позиция
        # неизвестна — G2P получает все гласные полными, а ударение не
        # оценивается.
        g2p_stress = stress if has_vowels and (explicit or len(
            [letter for letter in display if letter in VOWELS]
        ) == 1) else None
        if entry is None and oov_g2p:
            from stress_audio_qa.mobile.oov_g2p import g2p_entry

            fallback = g2p_entry(display, g2p_stress)
            if fallback is not None:
                entry = Entry(
                    word=normalize_word(display), stress=fallback.stress,
                    phones=fallback.phones, stressed=fallback.stressed, count=0,
                )
                source = "g2p"
        elif entry is not None and oov_g2p and entry.count <= RARE_ENTRY_MAX_COUNT:
            from stress_audio_qa.mobile.oov_g2p import g2p_entry

            # Редкий вход мог быть собран со сдвинутой границей слова; если
            # согласный скелет расходится с G2P, доверяем G2P, а не одному
            # наблюдению учителя. Ударение из текста/входа сохраняем.
            requested = g2p_stress
            if requested is None:
                requested = entry_stressed_ordinal(entry)
            fallback = g2p_entry(display, requested)
            if fallback is not None and structural_divergence(
                entry.phones, fallback.phones
            ) >= RARE_ENTRY_DIVERGENCE:
                entry = Entry(
                    word=normalize_word(display), stress=fallback.stress,
                    phones=fallback.phones, stressed=fallback.stressed, count=0,
                )
                source = "g2p"
        expected = (
            expected_phones(
                entry, token_to_id,
                stress_override=override, stress_explicit=explicit,
                estimated=source == "g2p",
            )
            if entry is not None else None
        )
        if expected is None:
            unknown.append(len(words))
            words.append(ExpectedWord(display, len(phones), len(phones)))
            continue
        if source == "g2p":
            # Регистрируем слово как G2P только после успешной конвертации
            # телефонов в токены: иначе OOV попал бы в мягкий режим.
            g2p.append(len(words))
        start = len(phones)
        for item in expected:
            phones.append(ExpectedPhone(
                token=item.token,
                token_id=item.token_id,
                word=len(words),
                stress=item.stress,
                word_final=item.word_final,
                next_token=item.next_token,
                stress_explicit=item.stress_explicit,
                estimated=item.estimated,
            ))
        words.append(ExpectedWord(display, start, len(phones), source))
    return phones, words, unknown, g2p


def merged_counts(records: Iterable[Sequence[WordPhones]]) -> Counter[tuple[str, int, tuple[str, ...], int]]:
    """Свернуть разметку реплик в счётчики вариантов произношения."""
    counts: Counter[tuple[str, int, tuple[str, ...], int]] = Counter()
    for words in records:
        for item in words:
            counts[(item.word, item.stress, item.phones, item.stressed)] += 1
    return counts


def summary(counts: Counter[tuple[str, int, tuple[str, ...], int]]) -> dict[str, Any]:
    """Покрытие и разнообразие вариантов для отчёта строителя."""
    words = {word for (word, _, _, _) in counts}
    keys = {(word, stress) for (word, stress, _, _) in counts}
    per_word: dict[str, set[tuple[str, ...]]] = {}
    for (word, _, phones, _) in counts:
        per_word.setdefault(word, set()).add(phones)
    variants = Counter(len(values) for values in per_word.values())
    return {
        "words": len(words),
        "keys": len(keys),
        "occurrences": sum(counts.values()),
        "variants_per_word": dict(sorted(variants.items())),
        "top": [
            {"word": word, "stress": stress, "phones": list(phones), "count": count}
            for (word, stress, phones, _), count in counts.most_common(10)
        ],
    }
