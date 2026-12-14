"""Пайплайн QA: аудио + ожидаемый текст → метаданные и два контура вердикта.

Строгий контур сравнивает свободный разбор с текстом; рядом считаются терпимый
фонетический постериор и отдельная сводка ударения. Порядок фиксирован и
одинаков для любого источника аудио:

1. свободный greedy-разбор буквенной головы — единственное свидетельство того,
   что слово действительно прозвучало;
2. принудительный CTC-Viterbi по ожидаемым буквам — только таймкоды и
   свидетельства, он не может «доказать» наличие слова;
3. жадные сегменты телефонной головы, привязка к словам по середине;
4. дифф ожидаемых и свободных слов, проверки гласных/согласных/ударения;
5. VAD по энергии самой записи — паузы и подрезка границ.

``meta.source`` (TTS/человек) нигде не читается: критерии не зависят от
источника. Если аудио слишком короткое, кадров нет или Viterbi не помещается в
лимит, отчёт получает UNKNOWN с причиной, а не пустой PASS.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from stress_audio_qa import align, audio, evaluation, inference, inventory
from stress_audio_qa.inference import batch_head_log_probs, trim_cache
from stress_audio_qa.text_stress import VOWELS
from stress_audio_qa.verdict import Verdict

from . import checks, decode, diff, phonetic, text, vad
from .types import (
    SCHEMA_VERSION,
    ConsonantReport,
    DiffRow,
    ExpectedWord,
    FreeWord,
    MatchReport,
    Pause,
    PhoneticReport,
    PhoneticSummary,
    PhoneSegment,
    QaItem,
    QaOptions,
    QaReport,
    QaSummary,
    SoundReport,
    StressReport,
    StressSummary,
    Syllable,
    TimedLetter,
    WordReport,
)

log = logging.getLogger(__name__)

BOUNDARY_STATUSES = ("boundary_merged", "boundary_split", "boundary_rewrapped")
EXACT_STATUSES = ("exact",) + BOUNDARY_STATUSES


def _round_ms(value: float | None) -> float | None:
    return None if value is None else round(float(value), 1)


def _timed_from_free(free_word: FreeWord, frame_ms: float) -> list[TimedLetter]:
    return [
        TimedLetter(
            token=letter.token,
            base=letter.base,
            start_frame=letter.start_frame,
            end_frame=letter.end_frame,
            start_ms=round(letter.start_frame * frame_ms, 1),
            end_ms=round(letter.end_frame * frame_ms, 1),
            first_lp=letter.first_lp,
            margin=letter.margin,
            acute=letter.acute,
        )
        for letter in free_word.letters
    ]


def _slice_free(free_word: FreeWord, offset: int, length: int, expected: str) -> FreeWord | None:
    letters = free_word.letters[offset : offset + length]
    if len(letters) != length or "".join(letter.base for letter in letters) != expected:
        return None
    return FreeWord(expected, tuple(letters), letters[0].start_frame, letters[-1].end_frame)


def _rewrapped_group(row: DiffRow, rows: list[DiffRow]) -> list[DiffRow]:
    """Непрерывный участок boundary_rewrapped: ожидаемые и распознанные идут подряд."""
    position = next((index for index, item in enumerate(rows) if item is row), None)
    if position is None:
        return [row]

    def adjacent(left: DiffRow, right: DiffRow) -> bool:
        return (
            left.status == right.status == "boundary_rewrapped"
            and left.expected_index is not None
            and right.expected_index == left.expected_index + 1
            and left.recognized_index is not None
            and right.recognized_index == left.recognized_index + 1
        )

    start = position
    while start > 0 and adjacent(rows[start - 1], rows[start]):
        start -= 1
    end = position
    while end + 1 < len(rows) and adjacent(rows[end], rows[end + 1]):
        end += 1
    return rows[start : end + 1]


def _free_for_expected(
    row: DiffRow,
    rows: list[DiffRow],
    expected: list[ExpectedWord],
    free_words: list[FreeWord],
) -> FreeWord | None:
    """Свободное слово, соответствующее ожидаемому, включая boundary-случаи."""
    if row.expected_index is None:
        return None
    word = expected[row.expected_index] if row.expected_index < len(expected) else None
    if word is None:
        return None
    if row.status == "exact" and row.recognized_index is not None:
        return free_words[row.recognized_index]
    if row.status == "boundary_merged" and row.recognized_index is not None:
        group = sorted(
            (
                item for item in rows
                if item.status == "boundary_merged"
                and item.recognized_index == row.recognized_index
                and item.expected_index is not None
            ),
            key=lambda item: item.expected_index,
        )
        offset = 0
        for item in group:
            if item.expected_index == row.expected_index:
                return _slice_free(free_words[row.recognized_index], offset, len(word.text), word.text)
            expected_word = expected[item.expected_index] if item.expected_index < len(expected) else None
            offset += len(expected_word.text) if expected_word is not None else 0
        return None
    if row.status == "boundary_rewrapped":
        if row.recognized_index is None:
            return None
        group = _rewrapped_group(row, rows)
        letters = tuple(
            letter
            for item in group
            if item.recognized_index is not None
            for letter in free_words[item.recognized_index].letters
        )
        offset = 0
        for item in group:
            if item.expected_index == row.expected_index:
                if len(letters) < offset + len(word.text):
                    return None
                slice_letters = letters[offset : offset + len(word.text)]
                if "".join(letter.base for letter in slice_letters) != word.text:
                    return None
                return FreeWord(word.text, slice_letters, slice_letters[0].start_frame, slice_letters[-1].end_frame)
            expected_word = expected[item.expected_index] if item.expected_index < len(expected) else None
            offset += len(expected_word.text) if expected_word is not None else 0
        return None
    if row.status == "boundary_split":
        if row.recognized_index is None:
            return None
        group = [
            item for item in rows
            if item.status == "boundary_split"
            and item.recognized_index is not None
            and abs(item.recognized_index - row.recognized_index) <= 1
        ]
        recognized = sorted(group, key=lambda item: item.recognized_index)
        letters = tuple(letter for item in recognized for letter in free_words[item.recognized_index].letters)
        if "".join(letter.base for letter in letters) != word.text:
            return None
        return FreeWord(word.text, letters, letters[0].start_frame, letters[-1].end_frame)
    return None


def _initial_spans(
    expected: list[ExpectedWord],
    rows: list[DiffRow],
    free_words: list[FreeWord],
    forced: dict[int, list[TimedLetter]],
    frame_ms: float,
    prefer_forced: bool = False,
) -> tuple[list[list[float] | None], list[str]]:
    """Начальные спаны слов и источник каждого спана."""
    spans: list[list[float] | None] = [None] * len(expected)
    sources: list[str] = ["none"] * len(expected)
    recognized_span = {
        index: [round(free.start_frame * frame_ms, 1), round(free.end_frame * frame_ms, 1)]
        for index, free in enumerate(free_words)
    }
    for word in expected:
        row = diff.match_of(rows, word.index)
        if row is None or row.status == "unsupported":
            continue
        if prefer_forced:
            # Таймкоды для нарезки: ожидаемое слово и его forced-спан важнее
            # свободного распознавания, которое на синтезе часто ошибается.
            span = decode.forced_word_span(forced.get(word.index, []))
            if span is not None:
                spans[word.index] = [span[0], span[1]]
                sources[word.index] = "forced"
                continue
        if row.status in ("exact", "substituted", "boundary_split") and row.recognized_index is not None:
            spans[word.index] = list(recognized_span[row.recognized_index])
            sources[word.index] = "recognized"
        elif row.status == "boundary_merged" and row.recognized_index is not None:
            spans[word.index] = list(recognized_span[row.recognized_index])
            sources[word.index] = "boundary"
        elif row.status == "missing":
            forced_letters = forced.get(word.index, [])
            span = decode.forced_word_span(forced_letters)
            if span is not None:
                spans[word.index] = [span[0], span[1]]
                sources[word.index] = "forced"
    # Склейка: делим общий спан пропорционально длине ожидаемых слов.
    groups: dict[int, list[DiffRow]] = {}
    for row in rows:
        if row.status == "boundary_merged" and row.expected_index is not None and row.recognized_index is not None:
            groups.setdefault(row.recognized_index, []).append(row)
    for recognized_index, group in groups.items():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda item: item.expected_index)
        span = recognized_span[recognized_index]
        total = sum(len(expected[item.expected_index].text) for item in ordered)
        if total == 0:
            continue
        offset = 0
        for item in ordered:
            length = len(expected[item.expected_index].text)
            start = span[0] + (span[1] - span[0]) * offset / total
            end = span[0] + (span[1] - span[0]) * (offset + length) / total
            if sources[item.expected_index] != "forced":
                spans[item.expected_index] = [round(start, 1), round(end, 1)]
                sources[item.expected_index] = "boundary"
            offset += length
    # Разрез: ожидаемое слово занимает оба свободных слова.
    for row in rows:
        if row.status == "boundary_split" and row.expected_index is not None and row.recognized_index is not None:
            group = sorted(
                (
                    item for item in rows
                    if item.status == "boundary_split"
                    and item.recognized_index is not None
                    and abs(item.recognized_index - row.recognized_index) <= 1
                ),
                key=lambda item: item.recognized_index,
            )
            if len(group) >= 2 and sources[row.expected_index] != "forced":
                spans[row.expected_index] = [recognized_span[group[0].recognized_index][0], recognized_span[group[-1].recognized_index][1]]
                sources[row.expected_index] = "boundary"
    # Перегруппировка: два и более распознанных слова делятся между ожидаемыми.
    seen: set[int] = set()
    for row in rows:
        if row.status != "boundary_rewrapped" or row.expected_index is None or row.recognized_index is None:
            continue
        if row.expected_index in seen:
            continue
        group = _rewrapped_group(row, rows)
        for item in group:
            if item.expected_index is not None:
                seen.add(item.expected_index)
        recognized = [item.recognized_index for item in group if item.recognized_index is not None]
        if not recognized:
            continue
        span = [
            min(recognized_span[index][0] for index in recognized),
            max(recognized_span[index][1] for index in recognized),
        ]
        total = sum(len(expected[item.expected_index].text) for item in group if item.expected_index is not None)
        if total == 0:
            continue
        offset = 0
        for item in group:
            if item.expected_index is None:
                continue
            length = len(expected[item.expected_index].text)
            start = span[0] + (span[1] - span[0]) * offset / total
            end = span[0] + (span[1] - span[0]) * (offset + length) / total
            if sources[item.expected_index] != "forced":
                spans[item.expected_index] = [round(start, 1), round(end, 1)]
                sources[item.expected_index] = "boundary"
            offset += length
    return spans, sources


def _span_source(row: DiffRow | None) -> str:
    if row is None:
        return "none"
    if row.status in EXACT_STATUSES or row.status == "substituted":
        return "recognized"
    if row.status == "missing":
        return "forced"
    return "none"


def _syllables(
    word: ExpectedWord,
    letters: list[TimedLetter],
    phones: list[PhoneSegment],
    span: list[float] | None,
) -> tuple[list[Syllable], bool]:
    """Слоги по гласным буквам: границы — середины между буквами/словами."""
    if word.n_vowels == 0:
        return [], True
    if span is None or len(letters) != len(word.text):
        return [], False
    positions = [index for index, letter in enumerate(word.text) if letter in VOWELS]
    result: list[Syllable] = []
    for ordinal, position in enumerate(positions):
        if ordinal == 0:
            start = span[0]
        else:
            previous = letters[positions[ordinal - 1]]
            start = round((previous.end_ms + letters[position].start_ms) / 2.0, 1)
        if ordinal + 1 == len(positions):
            end = span[1]
        else:
            following = letters[positions[ordinal + 1]]
            end = round((letters[position].end_ms + following.start_ms) / 2.0, 1)
        inside = [phone for phone in phones if start <= phone.peak_ms <= end]
        paired = next((phone for phone in inside if phone.base in inventory.BASE_VOWELS), None)
        result.append(Syllable(
            start_ms=start,
            end_ms=end,
            vowel=word.text[position],
            phone=paired.base if paired is not None else None,
            stressed=paired.stressed if paired is not None else None,
            phones=[phone.base for phone in inside],
        ))
    # Принудительные буквы могут выйти за сдвинутый спан; слоги не должны инвертироваться.
    previous_end = span[0]
    for syllable in result:
        start = max(previous_end, min(syllable.start_ms, span[1]))
        end = max(start, min(syllable.end_ms, span[1]))
        syllable.start_ms = round(start, 1)
        syllable.end_ms = round(end, 1)
        previous_end = end
    return result, len(result) == len(positions)


def _word_warnings(row: DiffRow | None, word: ExpectedWord, sound: SoundReport | None) -> list[str]:
    warnings: list[str] = []
    if row is not None and row.warning:
        warnings.append(row.warning)
    if word.warning:
        warnings.append(word.warning)
    if sound is not None:
        warnings.extend(sound.warnings)
    return warnings


def _build_word(
    word: ExpectedWord,
    row: DiffRow,
    span: list[float] | None,
    source: str,
    forced: dict[int, list[TimedLetter]],
    rows: list[DiffRow],
    expected: list[ExpectedWord],
    free_words: list[FreeWord],
    phones: list[PhoneSegment],
    frame_ms: float,
    phonetic_report: PhoneticReport | None,
    min_phonetic: float,
) -> WordReport:
    free_word = _free_for_expected(row, rows, expected, free_words)
    exact = row.status in EXACT_STATUSES
    letters = forced.get(word.index, [])
    if not letters and exact and free_word is not None:
        letters = _timed_from_free(free_word, frame_ms)
    own_phones = [phone for phone in phones if phone.word_index == word.index]
    vowels, sound, stress = checks.check_word(
        word, letters, own_phones, exact, free_word,
        phonetic=phonetic_report, min_phonetic=min_phonetic,
    )
    syllables, complete = _syllables(word, letters, own_phones, span)
    pause_before = 0.0 if span is not None else None
    pause_after = 0.0 if span is not None else None
    return WordReport(
        index=word.index,
        text=word.text,
        start_ms=span[0] if span is not None else None,
        end_ms=span[1] if span is not None else None,
        span_source=source,
        pause_before_ms=pause_before,
        pause_after_ms=pause_after,
        letters=letters,
        phones=own_phones,
        vowels=vowels,
        syllables=syllables,
        syllables_complete=complete,
        stress=stress,
        match=MatchReport(row.status, row.verdict, row.recognized_text, row.distance, row.ops, row.warning),
        sound=sound,
        phonetic=phonetic_report,
        warnings=_word_warnings(row, word, sound),
    )


def _build_extra(row: DiffRow, free_words: list[FreeWord], frame_ms: float) -> WordReport:
    free_word = free_words[row.recognized_index] if row.recognized_index is not None else None
    span = None if free_word is None else [round(free_word.start_frame * frame_ms, 1), round(free_word.end_frame * frame_ms, 1)]
    letters = _timed_from_free(free_word, frame_ms) if free_word is not None else []
    return WordReport(
        index=None,
        text=row.recognized_text or "",
        start_ms=span[0] if span is not None else None,
        end_ms=span[1] if span is not None else None,
        span_source="recognized" if span is not None else "none",
        pause_before_ms=0.0 if span is not None else None,
        pause_after_ms=0.0 if span is not None else None,
        letters=letters,
        phones=[],
        vowels=[],
        syllables=[],
        syllables_complete=True,
        stress=StressReport(None, "none", None, None, None, None, Verdict.UNKNOWN, "not_applicable"),
        match=MatchReport(row.status, row.verdict, row.recognized_text, row.distance, row.ops, row.warning),
        sound=None,
        warnings=[row.warning] if row.warning else [],
    )


def _stress_summary(words: list[WordReport], options: QaOptions) -> StressSummary:
    """Точность ударения по решённым словам и покрытие по всем подходящим."""
    eligible = [
        report for report in words
        if report.index is not None and report.stress is not None
        and report.stress.expected is not None and len(report.vowels) >= 2
    ]
    decided = [report for report in eligible if report.stress is not None and report.stress.status in ("pass", "fail")]
    correct = sum(report.stress is not None and report.stress.status == "pass" for report in decided)
    wrong = len(decided) - correct
    accuracy = correct / len(decided) if decided else None
    coverage = len(decided) / len(eligible) if eligible else None
    if wrong > 0:
        verdict, reason = Verdict.FAIL, "stress_fail"
    elif not decided:
        verdict, reason = Verdict.UNKNOWN, "no_stress_decisions"
    elif coverage is not None and coverage < options.stress_min_coverage:
        verdict, reason = Verdict.UNKNOWN, "low_stress_coverage"
    else:
        verdict, reason = Verdict.PASS, None
    return StressSummary(
        verdict=verdict,
        accuracy=accuracy,
        coverage=coverage,
        eligible=len(eligible),
        decided=len(decided),
        correct=correct,
        wrong=wrong,
        unknown=len(eligible) - len(decided),
        reason=reason,
    )


def _combined_verdict(phonetic_summary: PhoneticSummary, stress_summary: StressSummary) -> Verdict:
    values = (phonetic_summary.verdict, stress_summary.verdict)
    if any(value is Verdict.FAIL for value in values):
        return Verdict.FAIL
    if any(value is Verdict.UNKNOWN for value in values):
        return Verdict.UNKNOWN
    return Verdict.PASS


def _summary(
    expected: list[ExpectedWord],
    rows: list[DiffRow],
    recognized: int,
    words: list[WordReport],
    forced_status: str,
    options: QaOptions,
) -> QaSummary:
    exact = sum(1 for row in rows if row.status == "exact")
    substituted = sum(1 for row in rows if row.status == "substituted")
    missing = sum(1 for row in rows if row.status == "missing")
    extra = sum(1 for row in rows if row.status == "extra")
    boundary = sum(1 for row in rows if row.status in BOUNDARY_STATUSES)
    unsupported = sum(1 for row in rows if row.status == "unsupported")
    vowel_fails = sum(
        1 for report in words
        if report.index is not None and report.sound is not None and report.sound.vowels_verdict is Verdict.FAIL
    )
    stress_pass = sum(1 for report in words if report.stress is not None and report.stress.status == "pass")
    stress_fail = sum(1 for report in words if report.stress is not None and report.stress.status == "fail")
    # Счётчик неизвестных строгого контура: phonetic_mismatch и skipped_word живут
    # только в новых summary.phonetic/stress и не меняют прежний overall.
    stress_unknown = sum(
        1 for report in words
        if report.stress is not None and report.stress.status in ("unknown", "skipped_vowel")
    )
    reasons: list[dict[str, Any]] = []
    hard_fail = any(row.verdict is Verdict.FAIL for row in rows) or vowel_fails > 0 or stress_fail > 0
    for row in rows:
        if row.verdict is Verdict.FAIL:
            reasons.append({
                "code": f"word_{row.status}",
                "wordIndex": row.expected_index,
                "expected": row.expected_text,
                "recognized": row.recognized_text,
            })
    for report in words:
        if report.index is None or report.sound is None or report.sound.vowels_verdict is not Verdict.FAIL:
            continue
        failed = [vowel.reason for vowel in report.vowels if vowel.verdict is Verdict.FAIL]
        reasons.append({
            "code": "vowel_fail",
            "wordIndex": report.index,
            "expected": report.text,
            "details": failed or ["no_vowels"],
        })
    for report in words:
        if report.stress is None or report.stress.status not in ("fail", "unknown", "skipped_vowel"):
            continue
        reasons.append({
            "code": "stress_" + report.stress.status,
            "wordIndex": report.index,
            "expected": report.text,
            "stress": report.stress.expected,
            "phone": report.stress.phone,
            "letter": report.stress.letter,
        })
    if any(row.status == "unsupported" for row in rows):
        reasons.append({"code": "unsupported_text"})
    if forced_status not in ("ok", "no_letters"):
        reasons.append({"code": "forced_" + forced_status})
    unknown = (
        not hard_fail
        and (
            any(row.status == "unsupported" for row in rows)
            or stress_unknown > 0
            or forced_status not in ("ok", "no_letters")
            or not any(word.supported for word in expected)
        )
    )
    if hard_fail:
        overall = Verdict.FAIL
    elif unknown:
        overall = Verdict.UNKNOWN
    else:
        overall = Verdict.PASS
    phonetic_summary = phonetic.summarize_phonetic(
        [report.phonetic for report in words if report.index is not None and report.phonetic is not None],
        options,
    )
    stress_summary = _stress_summary(words, options)
    return QaSummary(
        words=len(expected),
        recognized_words=recognized,
        exact=exact,
        substituted=substituted,
        missing=missing,
        extra=extra,
        boundary=boundary,
        unsupported=unsupported,
        vowel_fails=vowel_fails,
        stress_pass=stress_pass,
        stress_fail=stress_fail,
        stress_unknown=stress_unknown,
        overall=overall,
        reasons=reasons,
        phonetic=phonetic_summary,
        stress=stress_summary,
        verdicts={
            "text": overall,
            "phonetic": phonetic_summary.verdict,
            "stress": stress_summary.verdict,
            "combined": _combined_verdict(phonetic_summary, stress_summary),
        },
    )


class QaEngine:
    """Модель + параметры разбора; один экземпляр можно переиспользовать."""

    def __init__(self, model: Any, options: QaOptions | None = None, model_path: str | None = None, device: str = "cpu", canonical_path: str | None = None):
        self.model = model
        self.options = options or QaOptions()
        self.model_path = model_path
        self.device = str(device)
        self.canonical_path = canonical_path

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        device: str = "auto",
        options: QaOptions | None = None,
        canonical_path: str | Path | None = None,
    ) -> "QaEngine":
        """Загрузить экспортированную модель; ``device=auto`` — выбор CUDA/CPU."""
        from stress_audio_qa.model_ext import load_exported

        try:  # transformers шумит предупреждениями о весах — это не QA-диагностика
            import transformers

            transformers.logging.set_verbosity_error()
        except Exception:  # pragma: no cover - окружение без transformers
            pass
        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        inference.reference_math()
        model = load_exported(model_dir, device)
        opts = options or QaOptions()
        if canonical_path is not None:
            canonical = inventory.load_canonical(canonical_path)
            opts = replace(opts, canonical=canonical)
        elif opts.canonical is None:
            opts = replace(opts, canonical=inventory.DEFAULT_CANONICAL)
        actual_device = str(getattr(model, "device", device))
        return cls(model, opts, str(model_dir), actual_device, str(canonical_path) if canonical_path is not None else None)

    def _model_info(self) -> dict[str, Any]:
        return {
            "path": self.model_path,
            "device": self.device,
            "canonical": self.canonical_path is not None,
            "dictionary": self.options.dictionary is not None,
        }

    def _empty_report(
        self,
        raw_text: str,
        status: str,
        *,
        duration_ms: float = 0.0,
        sample_rate: int | None = None,
        decoded: bool = False,
        path: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> QaReport:
        """Отчёт без анализа: причина в summary/words, а не молчаливый PASS."""
        parsed = text.expected_words(raw_text, self.options)
        words: list[WordReport] = []
        for word in parsed.words:
            words.append(WordReport(
                index=word.index,
                text=word.text,
                start_ms=None,
                end_ms=None,
                span_source="none",
                pause_before_ms=None,
                pause_after_ms=None,
                stress=StressReport(None, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "not_applicable"),
                match=MatchReport(status, Verdict.UNKNOWN, None, None, [], status),
            ))
        rate = sample_rate if sample_rate is not None else self.options.sample_rate
        phonetic_summary = PhoneticSummary(Verdict.UNKNOWN, None, None, 0, 0, 0, 0, 0, status)
        stress_summary = _stress_summary(words, self.options)
        return QaReport(
            schema=SCHEMA_VERSION,
            model=self._model_info(),
            audio={"durationMs": round(duration_ms, 1), "sampleRate": rate, "decoded": decoded, "path": path},
            text={
                "raw": raw_text,
                "cleaned": parsed.cleaned,
                "ignoredTags": list(parsed.ignored),
                "words": len(parsed.words),
                "warnings": list(parsed.warnings),
            },
            timing={"frames": 0, "frameMs": None, "durationMs": round(duration_ms, 1), "forced": status, "viterbiScore": None, "phoneSegments": 0, "vad": None},
            words=words,
            pauses=[],
            summary=QaSummary(
                words=len(parsed.words), recognized_words=0, exact=0, substituted=0, missing=0,
                extra=0, boundary=0, unsupported=0, vowel_fails=0, stress_pass=0, stress_fail=0,
                stress_unknown=0, overall=Verdict.UNKNOWN, reasons=[{"code": status}],
                phonetic=phonetic_summary, stress=stress_summary,
                verdicts={"text": Verdict.UNKNOWN, "phonetic": Verdict.UNKNOWN, "stress": stress_summary.verdict, "combined": Verdict.UNKNOWN},
            ),
            warnings=list(parsed.warnings) + [status],
            meta=meta,
        )

    def analyze_log_probs(
        self,
        phone_log_probs: np.ndarray,
        letter_log_probs: np.ndarray,
        duration_ms: float,
        raw_text: str,
        *,
        samples: np.ndarray | None = None,
        sample_rate: int | None = None,
        decoded: bool = False,
        path: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> QaReport:
        """Тестируемое ядро: обе головы уже посчитаны, аудио не требуется."""
        phone_lp = np.asarray(phone_log_probs, dtype=np.float32)
        letter_lp = np.asarray(letter_log_probs, dtype=np.float32)
        if phone_lp.ndim != 2 or letter_lp.ndim != 2:
            raise ValueError("log-probs должны быть матрицами [кадры, классы]")
        frames = int(letter_lp.shape[0])
        if frames <= 0 or int(phone_lp.shape[0]) != frames:
            raise ValueError("число кадров голов не совпадает или равно нулю")
        if frames > self.options.max_frames:
            return self._empty_report(raw_text, "audio_too_long", duration_ms=duration_ms, sample_rate=sample_rate, decoded=decoded, path=path, meta=meta)
        frame_ms = float(duration_ms) / frames
        parsed = text.expected_words(raw_text, self.options)
        if not parsed.words:
            return self._empty_report(raw_text, "no_text", duration_ms=duration_ms, sample_rate=sample_rate, decoded=decoded, path=path, meta=meta)
        free_words = decode.free_letter_words(letter_lp, self.model)
        forced, forced_status, viterbi_score = decode.forced_letter_timings(
            letter_lp, list(parsed.words), self.model, frame_ms, self.options
        )
        phones = decode.phone_segments(phone_lp, self.model, frame_ms)
        rows = diff.diff_words(list(parsed.words), free_words)
        spans, sources = _initial_spans(
            list(parsed.words), rows, free_words, forced, frame_ms,
            prefer_forced=self.options.prefer_forced_spans,
        )
        spans = decode.stabilize_spans(spans, float(duration_ms))
        vad_info = None
        pauses: list[Pause] = []
        if samples is not None:
            wave = np.asarray(samples, dtype=np.float32).reshape(-1)
            if wave.size >= self.options.min_samples:
                spans, pauses, vad_info = vad.adjust_word_spans(spans, wave, float(duration_ms), self.options)
                spans = decode.stabilize_spans(spans, float(duration_ms))
        phones, unassigned = decode.assign_phones(phones, spans, frame_ms)
        families = phonetic.letter_families(inventory.letter_vocab())
        phonetic_reports = {
            word.index: phonetic.score_letters(
                forced.get(word.index, []), letter_lp, families, self.options,
            )
            for word in parsed.words
        }

        words: list[WordReport] = []
        expected_by_index = {word.index: word for word in parsed.words}
        rows_by_expected = {row.expected_index: row for row in rows if row.expected_index is not None}
        for word in parsed.words:
            row = rows_by_expected.get(word.index)
            if row is None:
                row = DiffRow(word.index, None, "unsupported", Verdict.UNKNOWN, word.text, None)
            words.append(_build_word(
                word, row, spans[word.index], sources[word.index], forced,
                rows, list(parsed.words), free_words, phones, frame_ms,
                phonetic_reports.get(word.index), self.options.stress_min_phonetic,
            ))
        for row in rows:
            if row.expected_index is None:
                words.append(_build_extra(row, free_words, frame_ms))
        for report in words:
            if report.index is None:
                continue
            for pause in pauses:
                if pause.word_after == report.index:
                    report.pause_before_ms = pause.duration_ms
                if pause.word_before == report.index:
                    report.pause_after_ms = pause.duration_ms
        words.sort(key=lambda report: (report.start_ms is None, report.start_ms if report.start_ms is not None else 0.0, report.index if report.index is not None else 10**9))

        summary = _summary(list(parsed.words), rows, len(free_words), words, forced_status, self.options)
        warnings = list(parsed.warnings)
        if forced_status not in ("ok", "no_letters"):
            warnings.append(f"forced_{forced_status}")
        if unassigned:
            warnings.append(f"unassigned_phones:{len(unassigned)}")
        return QaReport(
            schema=SCHEMA_VERSION,
            model=self._model_info(),
            audio={
                "durationMs": round(float(duration_ms), 1),
                "sampleRate": sample_rate if sample_rate is not None else self.options.sample_rate,
                "decoded": decoded,
                "path": path,
            },
            text={
                "raw": raw_text,
                "cleaned": parsed.cleaned,
                "ignoredTags": list(parsed.ignored),
                "words": len(parsed.words),
                "warnings": list(parsed.warnings),
            },
            timing={
                "frames": frames,
                "frameMs": round(frame_ms, 3),
                "durationMs": round(float(duration_ms), 1),
                "forced": forced_status,
                "viterbiScore": None if viterbi_score is None else round(viterbi_score, 3),
                "phoneSegments": len(phones),
                "vad": vad_info,
            },
            words=words,
            pauses=pauses,
            summary=summary,
            warnings=warnings,
            meta=meta,
        )

    def analyze_wave(self, samples: np.ndarray, raw_text: str, *, sample_rate: int | None = None, meta: dict[str, Any] | None = None) -> QaReport:
        """Проанализировать 16-кГц mono float32; путь не нужен."""
        rate = sample_rate if sample_rate is not None else self.options.sample_rate
        if rate != self.options.sample_rate:
            raise ValueError(f"нужен {self.options.sample_rate} Гц, получено {rate}; передискретизация — снаружи")
        wave = np.asarray(samples, dtype=np.float32).reshape(-1)
        if wave.size < self.options.min_samples:
            return self._empty_report(raw_text, "audio_too_short", duration_ms=wave.size * 1000.0 / rate, sample_rate=rate, decoded=False, meta=meta)
        if not np.isfinite(wave).all():
            return self._empty_report(raw_text, "audio_invalid", duration_ms=wave.size * 1000.0 / rate, sample_rate=rate, decoded=False, meta=meta)
        phone_lp, letter_lp = batch_head_log_probs(self.model, [np.ascontiguousarray(wave, dtype=np.float32)])
        duration_ms = wave.size * 1000.0 / rate
        return self.analyze_log_probs(
            phone_lp[0], letter_lp[0], duration_ms, raw_text,
            samples=wave, sample_rate=rate, decoded=False, meta=meta,
        )

    def analyze_file(self, path: str | Path, raw_text: str, *, meta: dict[str, Any] | None = None) -> QaReport:
        """WAV-файл; MP3/прочее конвертирует CLI внешним FFmpeg."""
        file_path = Path(path)
        if file_path.suffix.lower() not in (".wav", ".wave"):
            raise ValueError(f"библиотека читает только WAV: {file_path}; для MP3 используйте CLI")
        wave, rate = audio.read_wav(file_path, self.options.sample_rate)
        report = self.analyze_wave(wave, raw_text, sample_rate=rate, meta=meta)
        report.audio["path"] = str(file_path)
        report.audio["decoded"] = True
        return report

    def analyze_many(self, items: Iterable[QaItem]) -> list[QaReport]:
        """Пакетный прогон; ошибки одного элемента не скрываются — их ловит вызывающий."""
        reports: list[QaReport] = []
        for number, item in enumerate(items, 1):
            if isinstance(item.audio, np.ndarray):
                report = self.analyze_wave(item.audio, item.text, meta=item.meta)
            else:
                report = self.analyze_file(item.audio, item.text, meta=item.meta)
            if isinstance(item.meta, dict):
                report.meta = {**item.meta, "id": item.id}
            else:
                report.meta = {"id": item.id}
            reports.append(report)
            if number % 10 == 0:
                trim_cache()
        return reports
