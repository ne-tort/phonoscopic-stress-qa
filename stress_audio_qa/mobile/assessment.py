"""Отчёт проверки произношения по известному тексту.

Собирает вместе три слоя:

* skip-DP — что из ожидаемой цепочки реально прозвучало, а что пропущено;
* допустимые замены — какие расхождения нормальны (редукция, оглушение,
  палатализация), а какие являются ошибкой;
* свободный жадный декод — вставки (серии непарных токенов) и грубая
  проверка перестановки пропавшего слова.

Абсолютного балла нет: L2-калибровки не существует, поэтому ``calibrated``
всегда ``False``, а вердикт — ``OK | ISSUES | UNKNOWN``. ``UNKNOWN`` честно
означает «проверить не удалось» (нет выравнивания, пустая цель, OOV), а не
пустой PASS.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from stress_audio_qa.evaluation import Segment, levenshtein_align, segments
from stress_audio_qa.mobile import variants
from stress_audio_qa.mobile.skip_align import BLANK_ID, SkipAlignment, align_with_skips

MISSING = "missing"
SUBSTITUTION = "substitution"
OK = "ok"
NEAR = "near"

UNKNOWN_WORD = "unknown"
OK_WORD = "ok"
PARTIAL_WORD = "partial"
MISSING_WORD = "missing"
OUT_OF_ORDER_WORD = "out_of_order"

# Минимальная доля слов с лексиконом, при которой запись ещё оценивается.
# Один редкий OOV в длинной реплике не должен превращать всю проверку в
# UNKNOWN: слово честно помечается unknown, остальное проверяется. Ниже
# порога вердикт честно UNKNOWN — проверено слишком мало.
OOV_COVERAGE_FLOOR = 0.8

# Минимальная уверенность stress-головы, при которой расхождение ударения
# гейтит вердикт, если ударение не размечено в тексте явно. На чистой CV-речи
# ложные расхождения имели score 0,11–0,94, а расхождения на TTS с явной
# меткой — 0,998+. Порог не откалиброван на L2 и меняет только гейт:
# само расхождение остаётся в отчёте предупреждением.
STRESS_GATE_CONFIDENCE = 0.95


@dataclass(frozen=True)
class ExpectedPhone:
    """Ожидаемый телефон с привязкой к слову и ударению.

    ``stress``: 1 — ударная гласная, 0 — безударная, -1 — согласная/неизвестно.
    ``word_final`` — последний телефон слова (для конечного оглушения).
    ``next_token`` — следующий телефон того же слова (для ассимиляции по
    звонкости); на границе слова ``None``.
    """

    token: str
    token_id: int
    word: int
    stress: int = -1
    word_final: bool = False
    next_token: str | None = None
    # Ударение задано явной меткой в тексте (акут/+, ё), а не выведено из
    # лексикона. Только такое расхождение гейтит вердикт без запаса
    # уверенности stress-головы.
    stress_explicit: bool = False
    # Телефоны получены rule-based G2P, а не из train-лексикона: это оценка,
    # а не эталон. Ошибки на таком слове остаются предупреждениями.
    estimated: bool = False


@dataclass(frozen=True)
class ExpectedWord:
    text: str
    start: int  # первый индекс в expected_phones
    end: int  # не включая
    # ``lexicon`` — слово найдено в словаре; ``g2p`` — оценка для OOV.
    source: str = "lexicon"


def assess(
    posteriors: np.ndarray,
    log_probs: np.ndarray,
    expected_phones: Sequence[ExpectedPhone],
    expected_words: Sequence[ExpectedWord],
    *,
    frame_ms: float,
    stress_probabilities: np.ndarray | None = None,
    free_segments: Sequence[Segment] | None = None,
    id_to_token: dict[int, str] | None = None,
    text: str = "",
    blank_id: int = BLANK_ID,
    skip_penalty: float = 6.0,
    extra_insertion_run: int = 2,
    unknown_words: Sequence[int] = (),
) -> dict[str, Any]:
    """Полный отчёт по одной реплике.

    ``free_segments`` — жадный декод с кадрами (``evaluation.segments``); если
    не передан, пересчитывается из ``log_probs``. ``id_to_token`` нужен для
    отображения имён; без него в отчёте останутся id. ``extra_insertion_run`` —
    минимальная длина серии токенов свободного декода, не нашедших пары в
    ожидании, чтобы считать её лишней речью. Одиночный непарный токен —
    ошибка распознавания/допустимая замена, а не вставка; порог 2 откалиброван
    на dev (ложные срабатывания на чистой речи 0,5 % реплик).
    """
    probabilities = np.asarray(posteriors, dtype=np.float64)
    values = np.asarray(log_probs, dtype=np.float64)
    if probabilities.shape != values.shape or probabilities.ndim != 2:
        raise ValueError("posteriors и log_probs должны быть одной формы [frames, vocab]")
    if frame_ms <= 0:
        raise ValueError("frame_ms должен быть положительным")
    phones = list(expected_phones)
    words = list(expected_words)
    g2p_words = {index for index, word in enumerate(words) if word.source == "g2p"}
    _validate(phones, words, probabilities.shape[1], blank_id)
    names = id_to_token or {}
    names = {int(index): token for index, token in names.items()}
    if free_segments is None:
        free_segments = segments(values, blank_id)

    base = {
        "text": text,
        "frame_ms": float(frame_ms),
        "calibrated": False,
        "free_tokens": [names.get(int(segment.token_id), f"[ID:{int(segment.token_id)}]") for segment in free_segments],
    }
    unknown = sorted({int(index) for index in unknown_words if 0 <= int(index) < len(words)})
    if not phones:
        return _unknown(base, "no_expected_phones", phones, words, unknown)

    try:
        alignment = align_with_skips(
            values, [phone.token_id for phone in phones],
            blank_id=blank_id, skip_penalty=skip_penalty,
        )
    except ValueError as error:
        result = _unknown(base, f"alignment_failed: {error}", phones, words, unknown)
        return result

    stress_values = None
    if stress_probabilities is not None:
        stress_values = _sigmoid(np.asarray(stress_probabilities, dtype=np.float64).reshape(-1))
        if len(stress_values) != len(values):
            raise ValueError("stress_probabilities не совпадают по длине с кадрами")

    if free_segments is None:
        free_segments = segments(values, blank_id)

    phone_rows: list[dict[str, Any]] = []
    for index, phone in enumerate(phones):
        span = alignment.spans[index]
        if span is None:
            phone_rows.append(_missing_phone(index, phone, names))
            continue
        evidence = _evidence(
            probabilities, values, span, phone, stress_values, names, frame_ms, blank_id,
        )
        evidence["index"] = index
        comparison = variants.compare(
            phone.token, evidence["observed"],
            expected_stress=phone.stress,
            word_final=phone.word_final,
            next_token=phone.next_token,
        )
        status = {variants.OK: OK, variants.NEAR: NEAR}.get(comparison.status, SUBSTITUTION)
        evidence.update({"status": status, "reason": comparison.reason, "cost": comparison.cost})
        phone_rows.append(evidence)

    per_word_substitutions: Counter[int] = Counter()
    for row in phone_rows:
        if row["status"] == SUBSTITUTION:
            per_word_substitutions[int(row["word"])] += 1
    for row in phone_rows:
        if row["status"] == SUBSTITUTION:
            # Одиночная замена внутри класса телефонов статистически неотличима
            # от собственной ошибки модели на чистой речи (на CV test ложных
            # замен 3,7 % телефонов). Уровень «ошибки» требует либо перехода
            # гласный↔согласный, либо двух замен в одном слове; одиночная
            # внутриклассовая замена остаётся предупреждением.
            strong = row["reason"] == "class_mismatch" or per_word_substitutions[int(row["word"])] >= 2
            # Для G2P-слова это не эталон: замена остаётся предупреждением,
            # иначе rule-based оценка превращала бы редкие имена в ISSUES.
            if int(row["word"]) in g2p_words:
                strong = False
            row["severity"] = "error" if strong else "warning"
        elif row["status"] == NEAR:
            row["severity"] = "warning"

    word_rows, issues = _words(
        phones, words, phone_rows, alignment, values, free_segments,
        frame_ms=frame_ms, names=names, unknown=unknown, g2p_words=g2p_words,
    )
    # OOV-слово не входит в ожидаемую цепочку, и свободный декод видит его
    # произношение как «лишнюю речь». Маскируем только оценочные интервалы
    # OOV-слов, а не всю проверку вставок: настоящая вставка в остальной
    # реплике по-прежнему должна ловиться.
    oov_masks = [
        (float(row["start_ms"]), float(row["end_ms"]))
        for row in word_rows if row["status"] == UNKNOWN_WORD
    ]
    extra_issues = _free_insertions(
        free_segments, [phone.token_id for phone in phones],
        blank_id=blank_id, frame_ms=frame_ms, names=names,
        min_run=extra_insertion_run, masks=oov_masks,
    )
    for issue in extra_issues:
        # При OOV «лишняя речь» может быть остатком неизвестного слова:
        # показываем предупреждением, но вердикт на нём не строим. G2P-слово —
        # тоже неполное знание текста, поэтому вставка остаётся warning. На
        # полностью покрытом лексиконом тексте вставка — ошибка (ловля дублей).
        issue["severity"] = "warning" if unknown or g2p_words else "error"
    issues.extend(extra_issues)
    coverage = (len(words) - len(unknown)) / len(words) if words else 0.0
    counts = {
        "expected_phones": len(phones),
        "matched_phones": alignment.matched,
        "skipped_phones": len(phones) - alignment.matched,
        "expected_words": len(words),
        "missing_words": sum(1 for row in word_rows if row["status"] == MISSING_WORD),
        "partial_words": sum(1 for row in word_rows if row["status"] == PARTIAL_WORD),
        "partial_words_error": sum(
            1 for row in word_rows
            if row["status"] == PARTIAL_WORD
            and row["index"] not in g2p_words
            and (row["expected"] - row["matched"] >= 2 or row["coverage"] < 0.5)
        ),
        "out_of_order_words": sum(1 for row in word_rows if row["status"] == OUT_OF_ORDER_WORD),
        "substitutions": sum(1 for row in phone_rows if row["status"] == SUBSTITUTION),
        "substitutions_error": sum(1 for row in phone_rows if row["status"] == SUBSTITUTION and row.get("severity") == "error"),
        "substitutions_warning": sum(1 for row in phone_rows if row["status"] == SUBSTITUTION and row.get("severity") == "warning"),
        "near_misses": sum(1 for row in phone_rows if row["status"] == NEAR),
        "extra_runs": len(extra_issues),
        "extra_runs_error": 0 if unknown or g2p_words else len(extra_issues),
        "unknown_words": len(unknown),
        "g2p_words": len(g2p_words),
        "stress_evaluated": sum(1 for row in word_rows if row.get("stress_correct") is not None),
        "stress_mismatches": sum(1 for row in word_rows if row.get("stress_correct") is False),
        "stress_mismatches_error": sum(1 for row in word_rows if row.get("stress_severity") == "error"),
    }
    completeness_errors = (
        counts["missing_words"] + counts["partial_words_error"]
        + counts["out_of_order_words"] + counts["extra_runs_error"]
    )
    if completeness_errors:
        # Найденная потеря/вставка в покрытых словах сильнее неполного
        # покрытия: это факт, а не отсутствие данных.
        completeness = "ISSUES"
    elif coverage < OOV_COVERAGE_FLOOR:
        completeness = "UNKNOWN"
    else:
        completeness = OK
    pronunciation = OK if counts["substitutions_error"] == 0 else "ISSUES"
    overall = "ISSUES" if "ISSUES" in (completeness, pronunciation) else (
        "UNKNOWN" if "UNKNOWN" in (completeness, pronunciation) else "OK"
    )

    timecodes = {
        "phones": [
            {"index": row["index"], "start_ms": row["start_ms"], "end_ms": row["end_ms"]}
            for row in phone_rows if row["status"] != MISSING
        ],
        "words": [
            {"index": row["index"], "text": row["text"], "start_ms": row["start_ms"], "end_ms": row["end_ms"], "estimated": row["estimated"]}
            for row in word_rows
        ],
    }
    result = dict(base)
    result.update({
        "status": overall,
        "reason": (
            "partial_coverage" if unknown and coverage < OOV_COVERAGE_FLOOR
            else "aligned_partial_coverage" if unknown
            else "aligned"
        ),
        "coverage": round(coverage, 6),
        "alignment_score": round(float(alignment.score), 6),
        "skip_penalty": float(skip_penalty),
        "counts": counts,
        "timecodes": timecodes,
        "phones": phone_rows,
        "words": word_rows,
        "issues": issues,
        "unknown_words": unknown,
        "g2p_words": sorted(g2p_words),
        "verdict": {
            "pronunciation": pronunciation,
            "completeness": completeness,
            "calibrated": False,
            "reason": "no_l2_calibration",
        },
    })
    return result


def _validate(phones: Sequence[ExpectedPhone], words: Sequence[ExpectedWord], vocab: int, blank_id: int) -> None:
    previous = 0
    for index, word in enumerate(words):
        if word.start != previous or word.end < word.start:
            raise ValueError(f"Слово {index}: диапазоны телефонов должны идти подряд без пропусков")
        previous = word.end
    if previous != len(phones):
        raise ValueError("Слова не покрывают все ожидаемые телефоны")
    for index, phone in enumerate(phones):
        if not 0 <= phone.token_id < vocab or phone.token_id == blank_id:
            raise ValueError(f"Телефон {index}: id {phone.token_id} вне словаря или blank")
        if not 0 <= phone.word < len(words) or not words[phone.word].start <= index < words[phone.word].end:
            raise ValueError(f"Телефон {index}: слово {phone.word} не содержит его")


def _missing_phone(index: int, phone: ExpectedPhone, names: dict[int, str]) -> dict[str, Any]:
    return {
        "index": index,
        "token_id": phone.token_id,
        "token": phone.token if not names else names.get(phone.token_id, phone.token),
        "observed": None,
        "observed_id": None,
        "start_ms": None,
        "end_ms": None,
        "frames": 0,
        "posterior": None,
        "gop_raw": None,
        "entropy": None,
        "margin": None,
        "status": MISSING,
        "reason": "skipped",
        "cost": None,
        "stress": None,
        "word": phone.word,
        "expected_stress": phone.stress,
        "word_final": phone.word_final,
        "stress_explicit": bool(phone.stress_explicit),
    }


def _evidence(
    posteriors: np.ndarray,
    log_probs: np.ndarray,
    span: tuple[int, int],
    phone: ExpectedPhone,
    stress_values: np.ndarray | None,
    names: dict[int, str],
    frame_ms: float,
    blank_id: int,
) -> dict[str, Any]:
    start, end = span
    block = posteriors[start:end]
    log_block = log_probs[start:end]
    mean = block.mean(axis=0)
    blank_posterior = float(mean[blank_id])
    # Наблюдаемый телефон — лучший среди телефонов, не blank. Иначе на
    # одно-двухкадровом спане, где путь вынужденно стоит на blank, отчёт
    # называл бы «заменой» тишину, хотя модель просто слабо слышит телефон.
    phone_mass = mean.copy()
    phone_mass[blank_id] = -1.0
    observed_id = int(phone_mass.argmax())
    maximum = log_block.max(axis=1)
    sorted_block = np.sort(block, axis=1)
    stress = None
    if stress_values is not None and phone.stress >= 0:
        frame_values = stress_values[start:end]
        score = float(frame_values.mean())
        stress = {
            "score": round(score, 6),
            "std": round(float(frame_values.std()), 6),
            "expected": int(phone.stress),
            "predicted": int(score >= 0.5),
        }
    return {
        "index": None,  # заполняется вызывающим
        "token_id": int(phone.token_id),
        "token": names.get(phone.token_id, phone.token),
        "observed": names.get(observed_id, f"[ID:{observed_id}]"),
        "observed_id": observed_id,
        "start_ms": round(start * frame_ms, 1),
        "end_ms": round(end * frame_ms, 1),
        "frames": int(end - start),
        "posterior": round(float(block[:, phone.token_id].mean()), 6),
        "observed_posterior": round(float(mean[observed_id]), 6),
        "blank_posterior": round(blank_posterior, 6),
        "gop_raw": round(float((log_block[:, phone.token_id] - maximum).mean()), 6),
        "entropy": round(float((-(block * np.log(np.maximum(block, 1e-12))).sum(axis=1)).mean()), 6),
        "margin": round(float((sorted_block[:, -1] - sorted_block[:, -2]).mean()), 6) if block.shape[1] > 1 else 0.0,
        "stress": stress,
        "word": int(phone.word),
        "expected_stress": int(phone.stress),
        "word_final": bool(phone.word_final),
        "stress_explicit": bool(phone.stress_explicit),
    }


def _words(
    phones: Sequence[ExpectedPhone],
    words: Sequence[ExpectedWord],
    phone_rows: list[dict[str, Any]],
    alignment: SkipAlignment,
    values: np.ndarray,
    free_segments: Sequence[Segment],
    *,
    frame_ms: float,
    names: dict[int, str],
    unknown: Sequence[int],
    g2p_words: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    total_ms = len(values) * frame_ms
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for word_index, word in enumerate(words):
        subset = phone_rows[word.start:word.end]
        matched = [row for row in subset if row["status"] != MISSING]
        coverage = len(matched) / max(1, len(subset))
        if word_index in unknown:
            status = UNKNOWN_WORD
        elif not matched:
            status = MISSING_WORD
        elif coverage < 1.0:
            status = PARTIAL_WORD
        else:
            status = OK_WORD

        if status == MISSING_WORD or status == UNKNOWN_WORD:
            start_ms, end_ms = _missing_interval(word_index, words, phone_rows, frame_ms, total_ms)
            estimated = True
        else:
            start_ms = min(row["start_ms"] for row in matched)
            end_ms = max(row["end_ms"] for row in matched)
            estimated = False

        expected_stress = next((index for index, row in enumerate(subset) if row["expected_stress"] == 1), None)
        observed_stress = _observed_stress(subset, matched)
        stress_correct = None
        if expected_stress is not None and observed_stress is not None:
            stress_correct = expected_stress == observed_stress
        stress_score = _stress_score(subset) if expected_stress is not None else None

        if status == MISSING_WORD:
            if _out_of_order([row["token_id"] for row in subset], start_ms, end_ms, free_segments, frame_ms):
                status = OUT_OF_ORDER_WORD
                issues.append(_issue("out_of_order", word_index, word.text, subset, "error", "word_found_elsewhere"))
            else:
                issues.append(_issue("missing_word", word_index, word.text, subset, "error", "all_phones_skipped"))
        elif status == PARTIAL_WORD:
            # Пропуск одного телефона — шум выравнивания (в коротких словах он
            # даёт coverage 0,5). Ошибка полноты — потеря двух и более
            # телефонов или больше половины короткого слова.
            skipped = len(subset) - len(matched)
            severity = "error" if skipped >= 2 or coverage < 0.5 else "warning"
            if word_index in g2p_words:
                severity = "warning"
            issues.append(_issue("partial_word", word_index, word.text, subset, severity, "some_phones_skipped"))
            for row in subset:
                if row["status"] == MISSING:
                    issues.append(_issue("missing_phone", word_index, word.text, [row], severity, f"phone_{row['index']}_skipped"))
        elif status == UNKNOWN_WORD:
            issues.append(_issue("unknown_word", word_index, word.text, subset, "warning", "no_lexicon_entry"))
        for row in subset:
            if row["status"] == SUBSTITUTION:
                issues.append(_issue("substitution", word_index, word.text, [row], row.get("severity", "warning"), row["reason"]))
            elif row["status"] == NEAR:
                issues.append(_issue("near_miss", word_index, word.text, [row], "warning", row["reason"]))
        stress_explicit = any(row.get("stress_explicit") for row in subset)
        stress_severity = None
        if stress_correct is False:
            # Явная метка в тексте — эталон; без неё расхождение гейтит только
            # при высокой уверенности stress-головы, иначе остаётся шумом.
            strong = stress_explicit or (
                stress_score is not None and stress_score >= STRESS_GATE_CONFIDENCE
            )
            stress_severity = "error" if strong else "warning"
            issues.append(_issue("stress", word_index, word.text, subset, stress_severity, "stress_position"))

        rows.append({
            "index": word_index,
            "text": word.text,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "estimated": estimated,
            "phones": list(range(word.start, word.end)),
            "matched": len(matched),
            "expected": len(subset),
            "coverage": round(coverage, 6),
            "status": status,
            "source": word.source,
            "stress_expected": expected_stress,
            "stress_observed": observed_stress,
            "stress_correct": stress_correct,
            "stress_score": stress_score,
            "stress_explicit": stress_explicit,
            "stress_severity": stress_severity,
        })
    for issue in issues:
        if issue.get("word") in g2p_words:
            issue["source"] = "g2p"
    return rows, issues


def _missing_interval(
    word_index: int,
    words: Sequence[ExpectedWord],
    phone_rows: list[dict[str, Any]],
    frame_ms: float,
    total_ms: float,
) -> tuple[float, float]:
    """Оценочный интервал пропавшего слова — между соседними найденными телефонами."""
    before = [row["end_ms"] for row in phone_rows[:words[word_index].start] if row["status"] != MISSING]
    after = [row["start_ms"] for row in phone_rows[words[word_index].end:] if row["status"] != MISSING]
    start_ms = max(before) if before else 0.0
    end_ms = min(after) if after else total_ms
    if end_ms < start_ms:
        start_ms, end_ms = end_ms, start_ms
    return start_ms, end_ms


def _observed_stress(subset: Sequence[dict[str, Any]], matched: Sequence[dict[str, Any]]) -> int | None:
    candidates = [
        (index, row["stress"]["score"])
        for index, row in enumerate(subset)
        if row["status"] != MISSING and row.get("stress") is not None and row["stress"]["expected"] >= 0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[1])[0]


def _stress_score(subset: Sequence[dict[str, Any]]) -> float | None:
    scores = [row["stress"]["score"] for row in subset if row.get("stress") is not None]
    return round(max(scores), 6) if scores else None


def _issue(kind: str, word_index: int, word: str, rows: Sequence[dict[str, Any]], severity: str, reason: str) -> dict[str, Any]:
    return {
        "type": kind,
        "word": word_index,
        "text": word,
        "phones": [row["index"] for row in rows],
        "expected": [row["token"] for row in rows],
        "observed": [row.get("observed") for row in rows],
        "severity": severity,
        "reason": reason,
    }


def _free_insertions(
    free_segments: Sequence[Segment],
    tokens: Sequence[int],
    *,
    blank_id: int,
    frame_ms: float,
    names: dict[int, str],
    min_run: int,
    masks: Sequence[tuple[float, float]] = (),
) -> list[dict[str, Any]]:
    """Лишняя речь по свободному декоду: серия токенов, которой нет в ожидании.

    Ожидание и свободный декод сопоставляются по Левенштейну. Подряд идущие
    непарные токены свободного декода — вставка. Порог ``min_run`` (по
    умолчанию 2) обязателен: одиночный непарный токен почти всегда замена или
    ошибка распознавания, и считать его лишним словом — ложное срабатывание.
    Дублирование слова, свёдшееся к одному токену CTC, поэтому не ловится (см. docs).

    ``masks`` — интервалы OOV-слов в миллисекундах: их свободный декод не
    сопоставляется с ожиданием, и без маски OOV-слово выглядело бы вставкой.
    Маскируются только серии, чей центр попадает в интервал; остальная
    реплика проверяется как обычно.
    """
    if min_run < 1:
        raise ValueError("min_run должен быть положительным")
    items = [
        (int(segment.token_id), int(segment.start), int(segment.end))
        for segment in free_segments
        if int(segment.token_id) != blank_id
    ]
    observed = [token for token, _, _ in items]
    expected = [int(token) for token in tokens]
    if not observed or not expected:
        return []
    _, pairs = levenshtein_align(expected, observed)
    matched = {int(col) for row, col in pairs if row is not None and col is not None}
    issues: list[dict[str, Any]] = []
    start = None
    for index in range(len(observed) + 1):
        inside = index < len(observed) and index not in matched
        if inside and start is None:
            start = index
        elif not inside and start is not None:
            run_start_ms = items[start][1] * frame_ms
            run_end_ms = items[index - 1][2] * frame_ms
            center_ms = (run_start_ms + run_end_ms) / 2
            masked = any(left <= center_ms <= right for left, right in masks)
            if index - start >= min_run and not masked:
                issues.append({
                    "type": "extra_speech",
                    "word": None,
                    "text": "",
                    "phones": [],
                    "expected": [],
                    "observed": [names.get(token, f"[ID:{token}]") for token in observed[start:index]],
                    "severity": "warning",
                    "reason": "free_decode_insertions",
                    "start_ms": round(run_start_ms, 1),
                    "end_ms": round(run_end_ms, 1),
                })
            start = None
    return issues


def _out_of_order(
    sequence: Sequence[int],
    word_start_ms: float,
    word_end_ms: float,
    free_segments: Sequence[Segment],
    frame_ms: float,
    fraction: float = 0.6,
) -> bool:
    """Грубая проверка перестановки: фонемы пропавшего слова нашлись в другом месте.

    Ищем упорядоченную подпоследовательность не короче ``fraction`` слова в
    окне свободного декода вне оценочного интервала слова. Это эвристика:
    короткие слова и частые фонемы могут дать ложное срабатывание, поэтому
    требуем минимум два телефона.
    """
    if len(sequence) < 2:
        return False
    start_frame = int(round(word_start_ms / frame_ms))
    end_frame = int(round(word_end_ms / frame_ms))
    outside = [
        segment.token_id for segment in free_segments
        if segment.end <= start_frame or segment.start >= end_frame
    ]
    need = max(2, math.ceil(fraction * len(sequence)))
    width = len(sequence) + 2
    for offset in range(max(1, len(outside) - width + 1)):
        if _lcs(sequence, outside[offset:offset + width]) >= need:
            return True
    return False


def _lcs(left: Sequence[int], right: Sequence[int]) -> int:
    """Длина наибольшей общей подпоследовательности (порядок сохраняется)."""
    previous = [0] * (len(right) + 1)
    for item in left:
        current = [0] * (len(right) + 1)
        for index, other in enumerate(right, 1):
            current[index] = previous[index - 1] + 1 if item == other else max(previous[index], current[index - 1])
        previous = current
    return previous[-1]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _unknown(
    base: dict[str, Any],
    reason: str,
    phones: Sequence[ExpectedPhone],
    words: Sequence[ExpectedWord],
    unknown: Sequence[int],
) -> dict[str, Any]:
    result = dict(base)
    result.update({
        "status": "UNKNOWN",
        "reason": reason,
        "counts": {"expected_phones": len(phones), "expected_words": len(words)},
        "timecodes": {"phones": [], "words": []},
        "phones": [],
        "words": [],
        "issues": [],
        "unknown_words": list(unknown),
        "verdict": {
            "pronunciation": "UNKNOWN",
            "completeness": "UNKNOWN",
            "calibrated": False,
            "reason": reason,
        },
    })
    return result
