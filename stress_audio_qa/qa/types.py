"""Типы QA-контура: ожидаемый текст, свободный/принудительный разбор, отчёт.

Все решения вынесены в :class:`~stress_audio_qa.verdict.Verdict`; неопределённость
не подменяется числом. Таймкоды — миллисекунды от начала файла, интервалы
полуоткрытые ``[start, end)``. Уверенности — сырые log-шансы и запасы модели,
без калибровки под источник аудио.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stress_audio_qa.verdict import Verdict

SCHEMA_VERSION = "audio-qa/1"
MANIFEST_VERSION = "audio-qa-manifest/1"

# Округление отчёта: миллисекунды и log-шансы.
MS_DIGITS = 1
SCORE_DIGITS = 3


@dataclass(frozen=True)
class QaItem:
    """Единица пакетного прогона: идентификатор, аудио (путь или массив), текст и meta."""

    id: str
    audio: Any
    text: str
    meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class QaOptions:
    """Параметры разбора; не зависят от источника аудио.

    ``strip_brackets`` вырезает режиссёрские/SFX-метки ``[...]`` и ``{...}``;
    ``keep_brackets`` в CLI отключает только квадратные скобки. Порог тишины
    подстраивается под саму запись (перцентили энергии), а не под TTS/живую речь.
    """

    strip_brackets: bool = True
    min_pause_ms: float = 100.0
    silence_below_speech_db: float = 30.0
    merge_pauses_ms: float = 100.0
    max_frames: int = 60_000
    max_viterbi_cells: int = 20_000_000
    min_samples: int = 400
    sample_rate: int = 16_000
    canonical: dict[str, list[str]] | None = None
    dictionary: Any | None = None
    # Терпимая фонетика: средний постериор семейства ожидаемых букв.
    # Пороги — стартовые, получены на 41 Drama3-take против чужого текста;
    # это не калибровка на реальных галлюцинациях TTS.
    phonetic_pass_score: float = 0.83
    phonetic_fail_score: float = 0.50
    phonetic_min_letters: int = 10
    # Ударение судится по фонетически правдоподобному слову, а не только exact.
    stress_min_phonetic: float = 0.60
    stress_min_coverage: float = 0.80
    # Таймкоды слов для нарезки и караоке: брать спан из принудительного
    # Viterbi по ожидаемым буквам, а не из свободного распознавания. Свободная
    # голова на синтезе часто заменяет буквы; спан при этом остаётся, но его
    # границы зависят от ошибки декодирования. Forced-спан всегда относится
    # к ожидаемому слову и монотонен по построению. Вердикты QA не меняются.
    prefer_forced_spans: bool = False


@dataclass(frozen=True)
class ExpectedWord:
    """Слово ожидаемого текста после вырезания тегов.

    ``stress`` — номер ударной гласной (с нуля) либо ``None``; ``stress_source``
    называет источник: ``corpus`` (U+0301), ``yo``, ``dictionary``, ``single``,
    ``unmarked``, ``ambiguous``, ``bad_mark``, ``unsupported``.
    """

    index: int
    text: str
    n_vowels: int
    stress: int | None
    stress_source: str
    warning: str | None = None
    foreign: bool = False

    @property
    def supported(self) -> bool:
        return not self.foreign and bool(self.text)


@dataclass(frozen=True)
class FreeLetter:
    """Буква свободного greedy-вывода: сегмент кадров и свидетельства ударения."""

    token: str
    base: str
    start_frame: int
    end_frame: int
    first_lp: float
    margin: float | None
    acute: float | None
    stressed: bool


@dataclass(frozen=True)
class FreeWord:
    """Слово свободного вывода, собранное по границам ``|``."""

    text: str
    letters: tuple[FreeLetter, ...]
    start_frame: int
    end_frame: int


@dataclass
class TimedLetter:
    """Буква ожидаемого текста, посаженная на кадры принудительным CTC-Viterbi."""

    token: str
    base: str
    start_frame: int
    end_frame: int
    start_ms: float
    end_ms: float
    first_lp: float
    margin: float | None
    acute: float | None


@dataclass
class PhoneSegment:
    """Жадный сегмент телефонной головы; ``*_ms`` заполняются после привязки к слову."""

    token: str
    base: str
    stressed: bool
    start_frame: int
    end_frame: int
    first_lp: float
    margin: float | None
    acute: float | None
    word_index: int | None = None
    start_ms: float = 0.0
    end_ms: float = 0.0
    segment_start_ms: float = 0.0
    segment_end_ms: float = 0.0
    peak_ms: float = 0.0


@dataclass
class DiffRow:
    """Строка диффа «ожидаемое слово ↔ свободно распознанное»."""

    expected_index: int | None
    recognized_index: int | None
    status: str  # exact | substituted | missing | extra | boundary_merged | boundary_split | boundary_rewrapped | unsupported
    verdict: Verdict
    expected_text: str | None
    recognized_text: str | None
    distance: int | None = None
    ops: list[dict[str, Any]] = field(default_factory=list)
    warning: str | None = None


@dataclass
class PhoneticReport:
    """Терпимое фонетическое совпадение ожидаемого текста с аудио.

    ``score`` — средняя по кадрам forced-сегментов вероятность семейства ожидаемой
    буквы (обычная + ударная форма); ``top1`` — доля кадров, где семейство буквы
    оказалось лучшим классом. Это не калиброванная вероятность и не G2P.
    """

    score: float | None
    top1: float | None
    letters: int
    verdict: Verdict
    status: str  # pass | fail | unknown | not_scored
    reason: str | None = None


@dataclass
class VowelReport:
    """Гласная ожидаемого слова: пара с телефоном и решение по ударению."""

    letter: str
    start_ms: float | None
    end_ms: float | None
    phone: str | None
    phone_start_ms: float | None
    phone_end_ms: float | None
    phone_margin: float | None
    phone_acute: float | None
    phone_first_lp: float | None
    phone_stressed: bool | None
    letter_margin: float | None
    letter_acute: float | None
    letter_first_lp: float | None
    letter_stressed: bool
    expected_stress: int | None
    verdict: Verdict
    reason: str | None = None
    # Сырые парные вероятности из margin; не калиброваны.
    phone_stress_probability: float | None = None
    letter_stress_probability: float | None = None


@dataclass
class ConsonantReport:
    """Согласная буква и телефоны в её интервале; проверка мягкая (экспериментальная)."""

    letter: str
    status: str  # ok | mismatch | missing | not_checked
    start_ms: float | None
    end_ms: float | None
    phones: list[str] = field(default_factory=list)
    expected_families: list[str] = field(default_factory=list)


@dataclass
class Syllable:
    start_ms: float
    end_ms: float
    vowel: str
    phone: str | None
    stressed: bool | None
    phones: list[str] = field(default_factory=list)


@dataclass
class StressReport:
    expected: int | None
    expected_source: str
    phone: int | None
    letter: int | None
    confidence: float | None
    confidence_kind: str | None
    verdict: Verdict
    status: str  # pass | fail | unknown | not_applicable | not_provided | skipped_word | skipped_vowel | phonetic_mismatch
    basis: str = "both_heads_agree"  # + _forced и/или _partial у решений по неполным свидетельствам
    calibrated: bool = False
    # Вероятности по гласным: softmax по margin каждой головы; None, если
    # распределение неполное. Это относительный сигнал, не калибровка.
    phone_distribution: list[float] | None = None
    letter_distribution: list[float] | None = None
    phone_top_probability: float | None = None
    letter_top_probability: float | None = None


@dataclass
class SoundReport:
    vowels_verdict: Verdict
    consonants_verdict: Verdict
    experimental: bool = True
    consonants: list[ConsonantReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class MatchReport:
    status: str
    verdict: Verdict
    recognized: str | None
    distance: int | None
    ops: list[dict[str, Any]] = field(default_factory=list)
    warning: str | None = None


@dataclass
class WordReport:
    index: int | None
    text: str
    start_ms: float | None
    end_ms: float | None
    span_source: str  # recognized | forced | boundary | none
    pause_before_ms: float | None
    pause_after_ms: float | None
    letters: list[TimedLetter] = field(default_factory=list)
    phones: list[PhoneSegment] = field(default_factory=list)
    vowels: list[VowelReport] = field(default_factory=list)
    syllables: list[Syllable] = field(default_factory=list)
    syllables_complete: bool = True
    stress: StressReport | None = None
    match: MatchReport | None = None
    sound: SoundReport | None = None
    phonetic: PhoneticReport | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class Pause:
    word_before: int | None
    word_after: int | None
    start_ms: float
    end_ms: float
    duration_ms: float


@dataclass
class PhoneticSummary:
    """Сводка терпимой фонетики: взвешенные по буквам score/top1 и счётчики слов."""

    verdict: Verdict
    score: float | None
    top1: float | None
    letters: int
    words: int
    passed: int
    failed: int
    unknown: int
    reason: str | None = None


@dataclass
class StressSummary:
    """Сводка ударения: точность только по решённым словам, покрытие — отдельно."""

    verdict: Verdict
    accuracy: float | None
    coverage: float | None
    eligible: int
    decided: int
    correct: int
    wrong: int
    unknown: int
    reason: str | None = None


@dataclass
class QaSummary:
    """Итоги отчёта: legacy-счётчики строгого текста и новые контуры.

    ``overall``/``stress_*`` — прежний строгий контур: сравнение свободного
    декодирования с текстом. ``phonetic``/``stress``/``verdicts`` — аддитивный
    терпимый контур; его решения не переписывают ``overall``.
    """

    words: int
    recognized_words: int
    exact: int
    substituted: int
    missing: int
    extra: int
    boundary: int
    unsupported: int
    vowel_fails: int
    stress_pass: int
    stress_fail: int
    stress_unknown: int
    overall: Verdict
    reasons: list[dict[str, Any]] = field(default_factory=list)
    phonetic: PhoneticSummary | None = None
    stress: StressSummary | None = None
    verdicts: dict[str, Verdict] = field(default_factory=dict)


@dataclass
class QaReport:
    schema: str
    model: dict[str, Any]
    audio: dict[str, Any]
    text: dict[str, Any]
    timing: dict[str, Any]
    words: list[WordReport]
    pauses: list[Pause]
    summary: QaSummary
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] | None = None
