"""Проверки слова: гласные, согласные, ударение.

Жёсткие проверки (влияют на общий вердикт):

- в exact-слове есть хотя бы один гласный телефон;
- ударная гласная (сильная позиция) имеет парный гласный телефон.

Пропажа безударной гласной — нормальная редукция, поэтому это предупреждение,
а не FAIL. Согласные проверяются мягко: таблица семейств ``align.CONSONANT_FAMILIES``
не заменяет G2P, поэтому ``mismatch``/``missing`` пишутся в отчёт, но в v1 не гейтят.

Ударение: PASS/FAIL только при совпадении обеих голов; расхождение или отказ —
UNKNOWN. Это строгий критерий, одинаковый для TTS и живой речи; калибровка
вероятностей не утверждается.
"""

from __future__ import annotations

from stress_audio_qa import align, inference, inventory, tts_eval
from stress_audio_qa.text_stress import VOWELS
from stress_audio_qa.verdict import Verdict

from .decode import vowel_pairing
from .types import ConsonantReport, ExpectedWord, FreeWord, PhoneSegment, SoundReport, StressReport, TimedLetter, VowelReport


def _vowel_phone(phone: PhoneSegment | None) -> tuple[str | None, float | None, float | None, float | None, bool | None]:
    if phone is None:
        return None, None, None, None, None
    return phone.base, phone.start_ms, phone.end_ms, phone.first_lp, phone.stressed


def _free_letter(free_word: FreeWord | None, position: int):
    if free_word is None or position >= len(free_word.letters):
        return None
    return free_word.letters[position]


def check_vowels(word: ExpectedWord, letters: list[TimedLetter], phones: list[PhoneSegment], exact: bool, free_word: FreeWord | None) -> tuple[list[VowelReport], Verdict, list[str]]:
    """Пара «гласная буква ↔ гласный телефон» и жёсткая проверка ударной."""
    pairing, extra = vowel_pairing(letters, phones)
    phone_vowels = [phone for phone in phones if phone.base in inventory.BASE_VOWELS]
    warnings: list[str] = []
    if extra:
        warnings.append("extra_vowel_phone")
    reports: list[VowelReport] = []
    ordinal = 0
    required = word.stress
    if required is None and word.n_vowels == 1:
        required = 0
    for position, letter in enumerate(word.text):
        if letter not in VOWELS:
            continue
        timed = letters[position] if position < len(letters) else None
        phone = pairing.get(position)
        free = _free_letter(free_word, position) if exact else None
        start_ms = timed.start_ms if timed is not None else None
        end_ms = timed.end_ms if timed is not None else None
        phone_base, phone_start, phone_end, phone_first, phone_stressed = _vowel_phone(phone)
        letter_stressed = free.stressed if free is not None else False
        letter_margin = free.margin if free is not None else (timed.margin if timed is not None else None)
        letter_acute = free.acute if free is not None else (timed.acute if timed is not None else None)
        letter_first = free.first_lp if free is not None else (timed.first_lp if timed is not None else None)
        is_required = required is not None and ordinal == required
        verdict = Verdict.UNKNOWN
        reason: str | None = "skipped_word"
        if exact:
            if word.n_vowels == 0:
                reason = "no_vowels_expected"
            elif not phone_vowels:
                reason = "vowel_mismatch" if phones else "vowel_missing"
                verdict = Verdict.FAIL if is_required or word.stress is None else Verdict.UNKNOWN
            elif phone is None:
                if is_required:
                    verdict = Verdict.FAIL
                    reason = "stressed_vowel_missing"
                else:
                    reason = "vowel_reduced_to_zero"
                    warnings.append(f"vowel_reduced_to_zero:{letter}")
            else:
                verdict = Verdict.PASS
                reason = None
        reports.append(VowelReport(
            letter=letter,
            start_ms=start_ms,
            end_ms=end_ms,
            phone=phone_base,
            phone_start_ms=phone_start,
            phone_end_ms=phone_end,
            phone_margin=phone.margin if phone is not None else None,
            phone_acute=phone.acute if phone is not None else None,
            phone_first_lp=phone_first,
            phone_stressed=phone_stressed,
            letter_margin=letter_margin,
            letter_acute=letter_acute,
            letter_first_lp=letter_first,
            letter_stressed=letter_stressed,
            expected_stress=required,
            verdict=verdict,
            reason=reason,
        ))
        ordinal += 1
    if not exact:
        return reports, Verdict.UNKNOWN, warnings
    if word.n_vowels == 0:
        return reports, Verdict.PASS, warnings
    if any(report.verdict is Verdict.FAIL for report in reports):
        return reports, Verdict.FAIL, warnings
    if not phone_vowels:
        return reports, Verdict.FAIL, warnings
    return reports, Verdict.PASS, warnings


def _overlapping(phones: list[PhoneSegment], letter: TimedLetter) -> list[PhoneSegment]:
    inside = [phone for phone in phones if letter.start_ms <= phone.peak_ms <= letter.end_ms]
    if inside:
        return inside
    return [
        phone for phone in phones
        if phone.segment_start_ms < letter.end_ms and phone.segment_end_ms > letter.start_ms
    ]


def check_consonants(word: ExpectedWord, letters: list[TimedLetter], phones: list[PhoneSegment], exact: bool) -> tuple[list[ConsonantReport], Verdict]:
    """Мягкая проверка согласных: семейство телефона против буквы."""
    reports: list[ConsonantReport] = []
    if not exact:
        return reports, Verdict.UNKNOWN
    for position, letter in enumerate(word.text):
        if letter in VOWELS or letter in "ьъ":
            continue
        timed = letters[position] if position < len(letters) else None
        if timed is None:
            reports.append(ConsonantReport(letter, "missing", None, None, [], list(align.CONSONANT_FAMILIES.get(letter, ()))))
            continue
        candidates = _overlapping(phones, timed)
        families = list(align.CONSONANT_FAMILIES.get(letter, ()))
        tokens = [phone.base for phone in candidates]
        if not candidates:
            status = "missing"
        elif any(align.agrees(frozenset({letter}), phone.base) for phone in candidates):
            status = "ok"
        else:
            status = "mismatch"
        reports.append(ConsonantReport(letter, status, timed.start_ms, timed.end_ms, tokens, families))
    verdict = Verdict.PASS if all(report.status in ("ok", "not_checked") for report in reports) else Verdict.UNKNOWN
    return reports, verdict


def check_stress(word: ExpectedWord, exact: bool, free_word: FreeWord | None, vowel_reports: list[VowelReport]) -> StressReport:
    """Строгое решение об ударении: обе головы, только exact-слово, ≥2 гласных."""
    if word.stress is None:
        return StressReport(None, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "not_provided")
    if word.n_vowels < 2:
        return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "not_applicable")
    if not exact:
        return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "skipped_word")
    if free_word is None or len(free_word.letters) != len(word.text):
        return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "skipped_vowel")
    vowels: list[inference.Vowel] = []
    ordinal = 0
    for position, letter in enumerate(word.text):
        if letter not in VOWELS:
            continue
        free = free_word.letters[position]
        report = vowel_reports[ordinal]
        if report.phone is None:
            return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "skipped_vowel")
        vowels.append(inference.Vowel(
            letter=letter,
            letter_stressed=free.stressed,
            letter_margin=free.margin,
            letter_first_lp=free.first_lp,
            phone_token=report.phone,
            phone_stressed=report.phone_stressed,
            phone_margin=report.phone_margin,
            phone_first_lp=report.phone_first_lp,
            letter_acute=free.acute,
            phone_acute=report.phone_acute,
        ))
        ordinal += 1
    staged = inference.Word(word.text, vowels)
    phone_decision = inference.word_decision(staged, "phone", strict=False)
    letter_decision = tts_eval.letter_decision(vowels, strict=False)
    confidence = inference.word_confidence(staged, "phone")
    kind = "acute_delta" if confidence is not None else None
    if confidence is None:
        confidence = inference.word_confidence(staged, "letter")
    if confidence is None:
        margins = sorted((vowel.phone_margin for vowel in vowels if vowel.phone_margin is not None), reverse=True)
        if len(margins) >= 2:
            confidence = margins[0] - margins[1]
            kind = "margin_gap"
    if phone_decision is None or letter_decision is None:
        return StressReport(word.stress, word.stress_source, phone_decision, letter_decision, confidence, kind, Verdict.UNKNOWN, "unknown")
    if phone_decision == letter_decision == word.stress:
        return StressReport(word.stress, word.stress_source, phone_decision, letter_decision, confidence, kind, Verdict.PASS, "pass")
    if phone_decision == letter_decision and phone_decision != word.stress:
        return StressReport(word.stress, word.stress_source, phone_decision, letter_decision, confidence, kind, Verdict.FAIL, "fail")
    return StressReport(word.stress, word.stress_source, phone_decision, letter_decision, confidence, kind, Verdict.UNKNOWN, "unknown")


def check_word(word: ExpectedWord, letters: list[TimedLetter], phones: list[PhoneSegment], exact: bool, free_word: FreeWord | None) -> tuple[list[VowelReport], SoundReport, StressReport]:
    """Все проверки одного слова; звук и ударение возвращаются отдельно."""
    vowels, vowel_verdict, warnings = check_vowels(word, letters, phones, exact, free_word)
    consonants, consonant_verdict = check_consonants(word, letters, phones, exact)
    sound = SoundReport(vowel_verdict, consonant_verdict, True, consonants, warnings)
    stress = check_stress(word, exact, free_word, vowels)
    return vowels, sound, stress
