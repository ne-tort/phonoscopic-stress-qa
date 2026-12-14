"""Проверки слова: гласные, согласные, ударение.

Жёсткие проверки (влияют на общий вердикт):

- в exact-слове есть хотя бы один гласный телефон;
- ударная гласная (сильная позиция) имеет парный гласный телефон.

Пропажа безударной гласной — нормальная редукция, поэтому это предупреждение,
а не FAIL. Согласные проверяются мягко: таблица семейств ``align.CONSONANT_FAMILIES``
не заменяет G2P, поэтому ``mismatch``/``missing`` пишутся в отчёт, но не гейтят общий вердикт.

Ударение: PASS/FAIL только при совпадении обеих голов; расхождение или отказ —
UNKNOWN. Слово не обязано быть exact: при замене буквенная голова использует
forced-свидетельства (``basis="both_heads_agree_forced"``), а низкий фонетический
постериор закрывает суд (``phonetic_mismatch``). Пропавший телефон у неожидаемой
гласной не отбрасывает слово, если эта гласная заведомо безударна; такое решение
помечается ``basis="both_heads_agree_partial"`` (или ``..._forced_partial``) и
никогда не даёт FAIL. Это критерий, одинаковый для TTS и живой речи; калибровка
вероятностей не утверждается.
"""

from __future__ import annotations

from stress_audio_qa import align, inference, inventory, tts_eval
from stress_audio_qa.text_stress import VOWELS
from stress_audio_qa.verdict import Verdict

from .decode import vowel_pairing
from .phonetic import sigmoid, softmax
from .types import (
    ConsonantReport,
    ExpectedWord,
    FreeWord,
    PhoneticReport,
    PhoneSegment,
    SoundReport,
    StressReport,
    TimedLetter,
    VowelReport,
)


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
            phone_stress_probability=sigmoid(phone.margin if phone is not None else None),
            letter_stress_probability=sigmoid(letter_margin),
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


def _distributions(vowel_reports: list[VowelReport]) -> tuple[list[float] | None, list[float] | None, float | None, float | None]:
    """Softmax по margin каждой головы; None, если хотя бы одна гласная без двойника."""
    phone_values = [report.phone_margin for report in vowel_reports]
    letter_values = [report.letter_margin for report in vowel_reports]
    phone = softmax([float(value) for value in phone_values]) if phone_values and all(value is not None for value in phone_values) else None
    letter = softmax([float(value) for value in letter_values]) if letter_values and all(value is not None for value in letter_values) else None
    return phone, letter, max(phone) if phone else None, max(letter) if letter else None


def _partial_allowed(vowel_reports: list[VowelReport], expected: int | None) -> bool:
    """Можно ли судить слово без телефона у неожидаемых гласных.

    Ожидаемая ударная гласная обязана иметь телефон и буквенные свидетельства.
    Пропавший телефон допустим только у гласной, которая не может быть ударной:
    она не помечена, не ``ё``, и её буквенный margin строго ниже ожидаемого.
    Телефонных свидетельств должно остаться хотя бы два.
    """
    if expected is None or not 0 <= expected < len(vowel_reports):
        return False
    reference = vowel_reports[expected]
    if reference.phone is None or reference.letter_first_lp is None or reference.letter_margin is None:
        return False
    present = 0
    for report in vowel_reports:
        if report.letter_first_lp is None:
            return False
        if report.phone is not None:
            present += 1
            continue
        if report.letter_stressed or report.letter == "ё":
            return False
        if report.letter_margin is None or report.letter_margin >= reference.letter_margin:
            return False
    return present >= 2


def check_stress(
    word: ExpectedWord,
    exact: bool,
    free_word: FreeWord | None,
    vowel_reports: list[VowelReport],
    *,
    phonetic: PhoneticReport | None = None,
    min_phonetic: float | None = None,
) -> StressReport:
    """Решение об ударении по обеим головам; exact больше не обязателен.

    Слово судится, если у всех гласных есть телефонная пара либо пропавшие
    телефоны допустимы по :func:`_partial_allowed`, и фонетический постериор не
    ниже ``min_phonetic``. Для не-exact слова буквенная голова использует
    forced-свидетельства, поэтому ``basis`` отмечает это отдельно. Частичное
    свидетельство никогда не даёт FAIL: расхождение голов с ожиданием — UNKNOWN.
    """
    if word.stress is None:
        return StressReport(None, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "not_provided")
    if word.n_vowels < 2:
        return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "not_applicable")
    phone_distribution, letter_distribution, phone_top, letter_top = _distributions(vowel_reports)
    if min_phonetic is not None and phonetic is not None and phonetic.score is not None and phonetic.score < min_phonetic:
        return StressReport(
            word.stress, word.stress_source, None, None, None, None,
            Verdict.UNKNOWN, "phonetic_mismatch", "phonetic_gate", False,
            phone_distribution, letter_distribution, phone_top, letter_top,
        )
    if not vowel_reports:
        status = "skipped_word" if not exact else "skipped_vowel"
        return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, status)
    if len(vowel_reports) != word.n_vowels:
        return StressReport(word.stress, word.stress_source, None, None, None, None, Verdict.UNKNOWN, "skipped_vowel")
    if exact and (free_word is None or len(free_word.letters) != len(word.text)):
        return StressReport(
            word.stress, word.stress_source, None, None, None, None,
            Verdict.UNKNOWN, "skipped_vowel", "both_heads_agree", False,
            phone_distribution, letter_distribution, phone_top, letter_top,
        )
    partial = any(report.phone is None for report in vowel_reports)
    if partial and not _partial_allowed(vowel_reports, word.stress):
        return StressReport(
            word.stress, word.stress_source, None, None, None, None,
            Verdict.UNKNOWN, "skipped_vowel", "both_heads_agree", False,
            phone_distribution, letter_distribution, phone_top, letter_top,
        )
    vowels: list[inference.Vowel] = []
    ordinal = 0
    for position, letter in enumerate(word.text):
        if letter not in VOWELS:
            continue
        report = vowel_reports[ordinal]
        ordinal += 1
        if report.letter_first_lp is None:
            return StressReport(
                word.stress, word.stress_source, None, None, None, None,
                Verdict.UNKNOWN, "skipped_vowel", "both_heads_agree", False,
                phone_distribution, letter_distribution, phone_top, letter_top,
            )
        if exact and free_word is not None:
            free = free_word.letters[position]
            letter_stressed = free.stressed
            letter_margin = free.margin
            letter_first = free.first_lp
            letter_acute = free.acute
        else:
            letter_stressed = report.letter_stressed
            letter_margin = report.letter_margin
            letter_first = report.letter_first_lp
            letter_acute = report.letter_acute
        vowels.append(inference.Vowel(
            letter=letter,
            letter_stressed=letter_stressed,
            letter_margin=letter_margin,
            letter_first_lp=letter_first,
            phone_token=report.phone,
            phone_stressed=report.phone_stressed,
            phone_margin=report.phone_margin,
            phone_first_lp=report.phone_first_lp,
            letter_acute=letter_acute,
            phone_acute=report.phone_acute,
        ))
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
    basis = "both_heads_agree" if exact and free_word is not None and len(free_word.letters) == len(word.text) else "both_heads_agree_forced"
    if partial:
        basis += "_partial"
    if phone_decision is None or letter_decision is None:
        return StressReport(
            word.stress, word.stress_source, phone_decision, letter_decision, confidence, kind,
            Verdict.UNKNOWN, "unknown", basis, False,
            phone_distribution, letter_distribution, phone_top, letter_top,
        )
    if phone_decision == letter_decision == word.stress:
        verdict, status = Verdict.PASS, "pass"
    elif partial:
        verdict, status = Verdict.UNKNOWN, "unknown"
    elif phone_decision == letter_decision and phone_decision != word.stress:
        verdict, status = Verdict.FAIL, "fail"
    else:
        verdict, status = Verdict.UNKNOWN, "unknown"
    return StressReport(
        word.stress, word.stress_source, phone_decision, letter_decision, confidence, kind,
        verdict, status, basis, False,
        phone_distribution, letter_distribution, phone_top, letter_top,
    )


def check_word(
    word: ExpectedWord,
    letters: list[TimedLetter],
    phones: list[PhoneSegment],
    exact: bool,
    free_word: FreeWord | None,
    *,
    phonetic: PhoneticReport | None = None,
    min_phonetic: float | None = None,
) -> tuple[list[VowelReport], SoundReport, StressReport]:
    """Все проверки одного слова; звук и ударение возвращаются отдельно."""
    vowels, vowel_verdict, warnings = check_vowels(word, letters, phones, exact, free_word)
    consonants, consonant_verdict = check_consonants(word, letters, phones, exact)
    sound = SoundReport(vowel_verdict, consonant_verdict, True, consonants, warnings)
    stress = check_stress(word, exact, free_word, vowels, phonetic=phonetic, min_phonetic=min_phonetic)
    return vowels, sound, stress
