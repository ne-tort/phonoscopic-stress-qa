"""Разбор выходов обеих голов: свободные слова, forced-таймкоды, телефоны.

Свободное greedy-декодирование буквенной головы — единственное свидетельство
того, что именно прозвучало. Принудительный CTC-Viterbi по ожидаемому тексту
всегда находит путь и поэтому используется только для таймкодов и свидетельств,
но не как доказательство наличия слова.

Телефоны — жадные сегменты телефонной головы. Границы внутри слова считаются
по серединам между пиками; края слова — его границы. Это эвристика отображения,
а не фонетическая сегментация: в отчёте рядом лежат сырые кадры сегмента.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stress_audio_qa import alignment, evaluation, inventory
from stress_audio_qa.inference import ALIGN_TOLERANCE_FRAMES, align_by_time
from stress_audio_qa.text_stress import VOWELS

from .types import ExpectedWord, FreeLetter, FreeWord, PhoneSegment, QaOptions, TimedLetter


def _letter_vocab() -> dict[int, str]:
    return inventory.letter_vocab()


def free_letter_words(letter_log_probs: np.ndarray, model: Any) -> list[FreeWord]:
    """Свободный вывод буквенной головы, сгруппированный по ``|``."""
    vocab = _letter_vocab()
    stressed, plain = evaluation.twin_maps(vocab)
    stressed_ids = sorted(stressed.values())
    words: list[FreeWord] = []
    current: list[FreeLetter] = []
    for segment in evaluation.segments(letter_log_probs, model.letter_blank):
        token = vocab[segment.token_id]
        if token == inventory.WORD_BOUNDARY:
            if current:
                words.append(_close_word(current))
                current = []
            continue
        frames = letter_log_probs[segment.start : segment.end]
        current.append(FreeLetter(
            token=token,
            base=inventory.base_form(token),
            start_frame=segment.start,
            end_frame=segment.end,
            first_lp=float(letter_log_probs[segment.start, segment.token_id]),
            margin=evaluation.segment_margin(frames, segment.token_id, stressed, plain),
            acute=evaluation.acute_margin(frames, stressed_ids) if stressed_ids else None,
            stressed=inventory.is_stressed(token),
        ))
    if current:
        words.append(_close_word(current))
    return words


def _close_word(letters: list[FreeLetter]) -> FreeWord:
    return FreeWord(
        text="".join(letter.base for letter in letters),
        letters=tuple(letters),
        start_frame=letters[0].start_frame,
        end_frame=letters[-1].end_frame,
    )


def forced_letter_timings(
    letter_log_probs: np.ndarray,
    expected: list[ExpectedWord],
    model: Any,
    frame_ms: float,
    options: QaOptions,
) -> tuple[dict[int, list[TimedLetter]], str, float | None]:
    """Принудительный Viterbi ожидаемых букв: таймкоды по словам, статус и score."""
    vocab = _letter_vocab()
    ids = inventory.token_ids(vocab)
    target: list[int] = []
    owner: list[int] = []
    for word in expected:
        if not word.supported:
            continue
        if target:
            target.append(ids[inventory.WORD_BOUNDARY])
            owner.append(-1)
        for char in word.text:
            if char not in ids:
                return {}, "unsupported_char", None
            target.append(ids[char])
            owner.append(word.index)
    if not target:
        return {}, "no_letters", None
    cells = letter_log_probs.shape[0] * (2 * len(target) + 1)
    if cells > options.max_viterbi_cells:
        return {}, "too_long", None
    try:
        score, path = alignment.ctc_viterbi(letter_log_probs, target, model.letter_blank)
        intervals = alignment.target_intervals(path, len(target))
    except ValueError:
        return {}, "alignment_failed", None
    stressed, plain = evaluation.twin_maps(vocab)
    stressed_ids = sorted(stressed.values())
    result: dict[int, list[TimedLetter]] = {}
    for position, word_index in enumerate(owner):
        if word_index < 0:
            continue
        start, end = intervals[position]
        frames = letter_log_probs[start:end]
        token_id = target[position]
        result.setdefault(word_index, []).append(TimedLetter(
            token=vocab[token_id],
            base=inventory.base_form(vocab[token_id]),
            start_frame=start,
            end_frame=end,
            start_ms=round(start * frame_ms, 1),
            end_ms=round(end * frame_ms, 1),
            first_lp=float(letter_log_probs[start, token_id]),
            margin=evaluation.segment_margin(frames, token_id, stressed, plain),
            acute=evaluation.acute_margin(frames, stressed_ids) if stressed_ids else None,
        ))
    return result, "ok", float(score)


def phone_segments(phone_log_probs: np.ndarray, model: Any, frame_ms: float) -> list[PhoneSegment]:
    """Жадные сегменты телефонной головы с запасами ударения."""
    stressed, plain = evaluation.twin_maps(model.extended_id_to_token)
    stressed_ids = sorted(stressed.values())
    result: list[PhoneSegment] = []
    for segment in evaluation.segments(phone_log_probs, model.phone_blank):
        token = model.extended_id_to_token[segment.token_id]
        frames = phone_log_probs[segment.start : segment.end]
        result.append(PhoneSegment(
            token=token,
            base=inventory.base_form(token),
            stressed=inventory.is_stressed(token),
            start_frame=segment.start,
            end_frame=segment.end,
            first_lp=float(phone_log_probs[segment.start, segment.token_id]),
            margin=evaluation.segment_margin(frames, segment.token_id, stressed, plain),
            acute=evaluation.acute_margin(frames, stressed_ids) if stressed_ids else None,
            segment_start_ms=round(segment.start * frame_ms, 1),
            segment_end_ms=round(segment.end * frame_ms, 1),
            peak_ms=round((segment.start + segment.end) / 2.0 * frame_ms, 1),
        ))
    return result


def assign_phones(phones: list[PhoneSegment], spans: list[list[float] | None], frame_ms: float) -> tuple[list[PhoneSegment], list[PhoneSegment]]:
    """Привязать телефоны к словам по середине сегмента и посчитать границы показа."""
    present = [(index, span) for index, span in enumerate(spans) if span is not None]
    for phone in phones:
        midpoint = (phone.start_frame + phone.end_frame) / 2.0 * frame_ms
        owner = next((index for index, span in present if span[0] <= midpoint <= span[1]), None)
        if owner is None and present:
            owner = min(present, key=lambda pair: min(abs(midpoint - pair[1][0]), abs(midpoint - pair[1][1])))[0]
        phone.word_index = owner
    for index, span in present:
        own = sorted((phone for phone in phones if phone.word_index == index), key=lambda phone: phone.start_frame)
        last_end = span[0]
        for order, phone in enumerate(own):
            start = span[0] if order == 0 else round((own[order - 1].segment_end_ms + phone.segment_start_ms) / 2.0, 1)
            end = span[1] if order + 1 == len(own) else round((phone.segment_end_ms + own[order + 1].segment_start_ms) / 2.0, 1)
            start = max(span[0], min(start, span[1]))
            end = max(span[0], min(end, span[1]))
            start = max(start, last_end)
            end = max(end, start)
            phone.start_ms = round(start, 1)
            phone.end_ms = round(end, 1)
            last_end = end
    unassigned = [phone for phone in phones if phone.word_index is None]
    return phones, unassigned


def stabilize_spans(spans: list[list[float] | None], duration_ms: float) -> list[list[float] | None]:
    """Сделать спаны монотонными и неотрицательными; пересечения схлопываются встык.

    Спаны идут в порядке ожидаемых слов. Если принудительный спан оказался внутри
    соседнего распознанного (бывает у пропущенного слова), он сдвигается к концу
    предыдущего: лучше нулевая длина с честным ``spanSource``, чем инвертированный
    интервал в отчёте.
    """
    result: list[list[float] | None] = []
    previous_end = 0.0
    for span in spans:
        if span is None:
            result.append(None)
            continue
        start, end = sorted((max(0.0, float(span[0])), min(duration_ms, float(span[1]))))
        start = max(start, previous_end)
        end = max(start, end)
        if end > duration_ms:
            end = duration_ms
            start = min(start, end)
        result.append([start, end])
        previous_end = end
    return result


def free_word_span(word: FreeWord, frame_ms: float) -> tuple[float, float]:
    return round(word.start_frame * frame_ms, 1), round(word.end_frame * frame_ms, 1)


def forced_word_span(letters: list[TimedLetter]) -> tuple[float, float] | None:
    if not letters:
        return None
    return letters[0].start_ms, letters[-1].end_ms


def vowel_pairing(letters: list[TimedLetter], phones: list[PhoneSegment], tolerance: float = ALIGN_TOLERANCE_FRAMES) -> tuple[dict[int, PhoneSegment | None], list[PhoneSegment]]:
    """Монотонные пары «гласная буква ↔ гласный телефон» по кадрам внутри слова."""
    vowel_letters = [(index, letter) for index, letter in enumerate(letters) if letter.base in VOWELS]
    vowel_phones = [phone for phone in phones if phone.base in inventory.BASE_VOWELS]
    pairs = align_by_time(
        [(letter.start_frame + letter.end_frame) / 2.0 for _, letter in vowel_letters],
        [(phone.start_frame + phone.end_frame) / 2.0 for phone in vowel_phones],
        tolerance=tolerance,
    )
    result: dict[int, PhoneSegment | None] = {index: None for index, _ in vowel_letters}
    extra: list[PhoneSegment] = []
    for letter_index, phone_index in pairs:
        if letter_index is None:
            extra.append(vowel_phones[phone_index])
        else:
            result[vowel_letters[letter_index][0]] = vowel_phones[phone_index] if phone_index is not None else None
    return result, extra
