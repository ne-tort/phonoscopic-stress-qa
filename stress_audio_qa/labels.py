"""Цели обучения: телефоны (псевдоразметка base + ударные токены) и буквы (истинный текст).

Телефонная цель — greedy-вывод базовой модели без изменений, кроме ударных
гласных. Гласные текста выравниваются на гласные вывода (``align.align_vowels``):
равенство числа гласных не требуется, безударная может пропасть («чу́вством» →
``tɕus̪t̪vm``) или появиться лишняя редукция. Ударная позиция берётся из текста:

- полная гласная из канонической таблицы → тот же аллофон с U+0301;
- полная гласная вне таблицы → модальный ударный токен буквы (редкая замена —
  ошибка базовой модели, исправляется и считается);
- редуцированная в многосложном слове → тот же редуцированный аллофон с U+0301
  (``ɐ́ ə́ ɪ́ ʊ́``), качество не подменяется полной гласной;
- редуцированная в односложном слове → остаётся как есть: помеченное односложное слово
  получает ударный токен, только если base выдал на нём полную гласную и однозначно
  понятно, что эта гласная — его.

Ударный токен ставится только при однозначном выравнивании. Если у ударной
гласной многосложного слова нет пары или пары неоднозначны — реплика исключается
из телефонной цели с названной причиной. Односложное слово без своей гласной в
выводе (или с неясной парой) ничего не меняет: ставить ударный токен некуда.

Буквенная цель — буквы текста (ударная буква — отдельный токен) и ``|`` между
словами. Обе цели отбрасывают реплику целиком, если ударение не разрешено или в
тексте есть цифры/иностранные символы; телефонная дополнительно — при ``[UNK]``.
Причины отказа возвращаются, а не глотаются.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from stress_audio_qa import align
from stress_audio_qa.align import NOTHING, CostModel, align_vowels
from stress_audio_qa.inventory import BASE_VOWELS, FULL_VOWELS, UNK, WORD_BOUNDARY, stressed
from stress_audio_qa.text_stress import VOWELS, ResolvedText

IOTATED = "еёюя"  # гласные, перед которыми base выдаёт glide «j»
SIGNS = "ьъ"


@dataclass(frozen=True)
class TextVowel:
    letter: str
    stressed: bool
    n_vowels: int  # число гласных в слове
    source: str  # corpus | yo | dictionary | unmarked


@dataclass
class LabelResult:
    phone: list[int] | None = None
    letter: list[int] | None = None
    phone_status: str = "ok"  # ok | unk | foreign | stress_deleted | stress_ambiguous | <причина из текста> | no_pseudo
    letter_status: str = "ok"  # ok | foreign | <причина из текста>
    counts: dict[str, int] = field(default_factory=dict)


def text_vowels(resolved: ResolvedText) -> list[TextVowel]:
    """Гласные буквы текста по порядку с ударением и числом гласных в слове."""
    vowels: list[TextVowel] = []
    for word in resolved.words:
        if word.foreign:
            continue
        ordinal = 0
        for letter in word.letters:
            if letter in VOWELS:
                vowels.append(TextVowel(letter, word.stress[ordinal], len(word.stress), word.source))
                ordinal += 1
    return vowels


def vowel_positions(tokens: list[str]) -> list[int]:
    """Индексы гласных токенов (полных и редуцированных) в последовательности токенов."""
    return [index for index, token in enumerate(tokens) if token in BASE_VOWELS]


def vowel_neighbors(tokens: list[str]) -> list[tuple[str | None, str | None]]:
    """Для каждой гласной base — соседние согласные токены (None — не согласная)."""
    result: list[tuple[str | None, str | None]] = []
    for position in vowel_positions(tokens):
        before = align.consonant_neighbor(tokens[position - 1]) if position else None
        after = align.consonant_neighbor(tokens[position + 1]) if position + 1 < len(tokens) else None
        result.append((before, after))
    return result


def vowel_context(resolved: ResolvedText) -> list[tuple[frozenset[str], frozenset[str]]]:
    """Для каждой гласной текста — какие согласные base могла выдать вплотную к ней.

    Это якоря для выравнивания: пустое место обозначено ``align.NOTHING`` (столкновение
    гласных, край реплики), «й» — glide перед е, ё, ю, я и после разделительных знаков.
    """
    words = [word.letters for word in resolved.words if not word.foreign]
    contexts: list[tuple[frozenset[str], frozenset[str]]] = []
    for index, letters in enumerate(words):
        previous = words[index - 1] if index else ""
        following = words[index + 1] if index + 1 < len(words) else ""
        for position, letter in enumerate(letters):
            if letter in VOWELS:
                contexts.append((_letters_before(letters, position, previous, letter), _letters_after(letters, position, following)))
    return contexts


def _letters_before(letters: str, position: int, previous: str, letter: str) -> frozenset[str]:
    expected = {"й"} if letter in IOTATED else set()
    scan = position - 1
    while scan >= 0 and letters[scan] in SIGNS:
        expected.update({"й", NOTHING})
        scan -= 1
    if scan < 0:  # начало слова: согласная предыдущего слова, glide или ничего
        if previous and previous[-1] not in VOWELS and previous[-1] not in SIGNS:
            expected.add(previous[-1])
        elif letter not in IOTATED or not previous or previous[-1] in VOWELS:
            expected.add(NOTHING)
    elif letters[scan] in VOWELS:  # стык гласных внутри слова
        expected.add(NOTHING)
    else:
        expected.add(letters[scan])
    return frozenset(expected)


def _letters_after(letters: str, position: int, following: str) -> frozenset[str]:
    scan = position + 1
    while scan < len(letters) and letters[scan] in SIGNS:
        scan += 1
    if scan < len(letters):
        if letters[scan] in VOWELS:  # стык гласных внутри слова
            return frozenset({"й", NOTHING}) if letters[scan] in IOTATED else frozenset({NOTHING})
        return frozenset({letters[scan]})
    if following and following[0] not in VOWELS:  # начало следующего слова
        return frozenset({following[0]})
    if following and following[0] in IOTATED:  # следующее слово начинается с е, ё, ю, я: глайд или ничего
        return frozenset({"й", NOTHING})
    return frozenset({NOTHING})


def letter_target(resolved: ResolvedText, letter_ids: dict[str, int]) -> tuple[list[int] | None, str]:
    if not resolved.ok:
        return None, resolved.status
    if not resolved.letters_only:
        return None, "foreign"
    ids: list[int] = []
    for word in resolved.words:
        if ids:
            ids.append(letter_ids[WORD_BOUNDARY])
        ordinal = 0
        for letter in word.letters:
            if letter in VOWELS:
                if word.stress[ordinal] and letter + "\u0301" in letter_ids:
                    letter += "\u0301"
                ordinal += 1
            ids.append(letter_ids[letter])
    return ids, "ok"


def phone_target(
    base_ids: list[int],
    base_id_to_token: dict[int, str],
    extended_ids: dict[str, int],
    resolved: ResolvedText,
    canonical: dict[str, list[str]],
    costs: CostModel,
) -> tuple[list[int] | None, str, dict[str, int]]:
    """Телефонная цель в расширенном словаре либо отказ с причиной."""
    if not resolved.ok:
        return None, resolved.status, {}
    if not resolved.letters_only:
        return None, "foreign", {}
    tokens = [base_id_to_token[index] for index in base_ids]
    if UNK in tokens:
        return None, "unk", {}
    positions = vowel_positions(tokens)
    vowels = text_vowels(resolved)
    alignment = align_vowels(vowels, [tokens[position] for position in positions], costs, vowel_context(resolved), vowel_neighbors(tokens))
    counts: Counter[str] = Counter()
    output = list(base_ids)
    for index, vowel in enumerate(vowels):
        if not vowel.stressed:
            continue
        pair = alignment.pairs[index]
        token = tokens[positions[pair]] if pair is not None else None
        if vowel.n_vowels == 1:
            # Односложному слову метка не обязательна: ставить нечего, редукция или неясно,
            # на каком токене она — оставляем вывод base как есть.
            if token is None:
                counts["mono_deleted_kept"] += 1
            elif token not in FULL_VOWELS:
                counts["mono_reduced_kept"] += 1
            elif index in alignment.ambiguous:
                counts["mono_ambiguous_kept"] += 1
            else:
                output[positions[pair]] = extended_ids[stressed(token)]
                counts["mono_full_marked"] += 1
            continue
        if pair is None:
            return None, "stress_deleted", dict(counts)
        if index in alignment.ambiguous:
            return None, "stress_ambiguous", dict(counts)
        if costs.match_cost(vowel, token) >= align.MISMATCH:
            counts["stress_rare_pair"] += 1  # пары нет в таблицах, но обе соседние согласные совпали
        if token in FULL_VOWELS:
            if token not in canonical.get(vowel.letter, ()):
                token = canonical[vowel.letter][0]
                counts["stress_offtable"] += 1
            else:
                counts["stress_full_kept"] += 1
        else:
            # Редуцированная гласная в ударной позиции: сохраняем её качество и добавляем
            # U+0301. Подмена полной гласной учила модель игнорировать акустику: на живой
            # речи ударная редукция остаётся редуцированной, и ударение терялось.
            counts["stress_reduced_kept"] += 1
        output[positions[pair]] = extended_ids[stressed(token)]
    return output, "ok", dict(counts)


def make_labels(
    base_ids: list[int] | None,
    base_id_to_token: dict[int, str],
    extended_ids: dict[str, int],
    letter_ids: dict[str, int],
    resolved: ResolvedText,
    canonical: dict[str, list[str]],
    costs: CostModel,
) -> LabelResult:
    letter, letter_status = letter_target(resolved, letter_ids)
    if base_ids is None:
        return LabelResult(None, letter, "no_pseudo", letter_status)
    phone, phone_status, counts = phone_target(base_ids, base_id_to_token, extended_ids, resolved, canonical, costs)
    return LabelResult(phone, letter, phone_status, letter_status, counts)


def summary(results: list[LabelResult]) -> dict[str, object]:
    phone_status: Counter[str] = Counter()
    letter_status: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for result in results:
        phone_status[result.phone_status] += 1
        letter_status[result.letter_status] += 1
        counts.update(result.counts)
    return {
        "total": len(results),
        "phone_ok": sum(1 for result in results if result.phone is not None),
        "letter_ok": sum(1 for result in results if result.letter is not None),
        "phone_status": dict(phone_status),
        "letter_status": dict(letter_status),
        "counts": dict(counts),
    }
