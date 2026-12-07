"""Оценка ударения, букв и сохранности фонем: одни правила для базовой и дообученной модели.

Gold — позиция ударной гласной в слове с ≥2 гласными (метка корпуса, ``ё`` или однозначный
словарь). Выход модели выравнивается на текст тем же ``align.align_vowels``, что строил цели
обучения: слово оценивается, только если все его гласные встали в пару однозначно и в выводе
нет ``[UNK]``; исключённые слова считаются по причинам, а не пропадают.

Два семейства решающих правил на одних словах:

- ``heuristic`` — эвристика базовой модели «полная гласная = ударная»: строгое решение —
  единственная полная гласная слова, принудительное — полная гласная с наибольшим log-prob
  на первом кадре сегмента; без полных гласных решения нет;
- ``stress`` — ударные токены дообученной модели: строгое решение — единственный ударный
  токен, принудительное — гласная с наибольшим запасом ударения (максимум по кадрам сегмента
  разности log-prob ударного и безударного двойника); редуцированные гласные двойника не
  имеют и кандидатами не бывают. Запасы, меньшие ``MARGIN_TIE`` по модулю, считаются
  равными (строки двойников у инициализации расходятся только на float-шум) — тогда
  правило принуждения совпадает с эвристикой.

Парное сравнение идёт на общих оцениваемых словах; ворота G3 — принудительная точность
дообученной модели выше базы с непересекающимися 95% интервалами Wilson.

Слова ровно с двумя гласными дают ещё непрерывную оценку «какая гласная ударная»
(положительная — первая): CTC-forward двух полных гипотез реплики (нужен текст — known-text
scoring) и разность log-шансов ударного токена по сегментам гласных (только по выходу модели).
По ним считается AUC, а порог отказа калибровуется на отдельном сплите
(:func:`policy_report`) так, чтобы верхняя граница Wilson риска среди решённых была доказана.
Строгие правила без порога проверяются тем же способом (:func:`rule_report`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from stress_audio_qa import align, inventory, labels, policy
from stress_audio_qa.alignment import ctc_forward_score
from stress_audio_qa.features import VOWEL_TOKENS
from stress_audio_qa.russian import two_stress_hypotheses
from stress_audio_qa.text_stress import ResolvedText, VOWELS

Z = 1.959963984540054
FAMILIES = ("heuristic", "stress")
MIN_GATE_WORDS = 100  # меньше — интервалы ничего не доказывают
MARGIN_TIE = 1e-4  # запас ударения ближе к нулю — не свидетельство: у копий строк расхождение ~1e-6, решает log-prob
ERROR_EXAMPLES = 20
CLASSES = ("vowel_full", "vowel_reduced", "consonant", "boundary", "unk")


@dataclass(frozen=True)
class Segment:
    token_id: int
    start: int
    end: int  # не включая


@dataclass(frozen=True)
class Output:
    """Жадный вывод модели на реплике: токены сегментов и их свидетельства ударения."""

    tokens: list[str]
    first_lp: list[float]  # log-prob токена на первом кадре сегмента
    margins: list[float | None]  # запас ударения — максимум по кадрам сегмента; None — у токена нет двойника
    acute: list[float | None] | None = None  # log-шансы ударного токена по сегментам; None — в словаре нет ударных токенов


def segments(log_probs: np.ndarray, blank_id: int) -> list[Segment]:
    """Сегменты жадного вывода: подряд идущие кадры с одним argmax; blank отброшен."""
    best = np.asarray(log_probs).argmax(axis=1).tolist()
    result: list[Segment] = []
    start = 0
    for frame in range(1, len(best) + 1):
        if frame == len(best) or best[frame] != best[start]:
            if best[start] != blank_id:
                result.append(Segment(int(best[start]), start, frame))
            start = frame
    return result


def twin_maps(id_to_token: dict[int, str]) -> tuple[dict[int, int], dict[int, int]]:
    """(id полной гласной → id ударного двойника, id ударной → id безударного двойника)."""
    ids = inventory.token_ids(id_to_token)
    stressed: dict[int, int] = {}
    plain: dict[int, int] = {}
    for token, index in ids.items():
        if inventory.is_stressed(token):
            bare = ids[inventory.base_form(token)]
            stressed[bare] = index
            plain[index] = bare
    return stressed, plain


def segment_margin(frames: np.ndarray, token_id: int, stressed: dict[int, int], plain: dict[int, int]) -> float | None:
    """Максимум по кадрам сегмента log p(ударный двойник) − log p(безударный двойник)."""
    if token_id in plain:
        marked, bare = token_id, plain[token_id]
    elif token_id in stressed:
        marked, bare = stressed[token_id], token_id
    else:
        return None
    return float((frames[:, marked] - frames[:, bare]).max())


def acute_margin(frames: np.ndarray, stressed_ids: Sequence[int]) -> float:
    """Максимум по кадрам сегмента log-шансов выброса ударного токена: log p − log(1 − p).

    ``p`` — сумма вероятностей ударных токенов словаря на кадре. В отличие от запаса
    ударения определена для любого сегмента, включая редуцированные гласные.
    """
    probability = np.clip(np.exp(np.asarray(frames, dtype=np.float64)[:, list(stressed_ids)]).sum(axis=1), 1e-12, 1.0 - 1e-12)
    return float((np.log(probability) - np.log1p(-probability)).max())


def output_from_log_probs(log_probs: np.ndarray, blank_id: int, id_to_token: dict[int, str]) -> Output:
    stressed, plain = twin_maps(id_to_token)
    stressed_ids = sorted(stressed.values())
    tokens: list[str] = []
    first_lp: list[float] = []
    margins: list[float | None] = []
    acute: list[float | None] = []
    for segment in segments(log_probs, blank_id):
        tokens.append(id_to_token[segment.token_id])
        first_lp.append(float(log_probs[segment.start, segment.token_id]))
        margins.append(segment_margin(log_probs[segment.start : segment.end], segment.token_id, stressed, plain))
        acute.append(acute_margin(log_probs[segment.start : segment.end], stressed_ids) if stressed_ids else None)
    return Output(tokens, first_lp, margins, acute if stressed_ids else None)


@dataclass(frozen=True)
class WordScore:
    """Слово с ≥2 гласными и выходные гласные, выровненные на его гласные."""

    utterance: str
    word: str
    gold: int  # позиция ударной гласной (с нуля)
    n_vowels: int
    source: str  # corpus | yo | dictionary | unmarked
    homograph: bool
    status: str  # ok | unaligned | ambiguous | unk
    vowel_tokens: list[str]  # выходные токены гласных слова в базовой форме, без удалённых
    stressed: list[bool]  # какие из них модель выдала ударными
    first_lp: list[float]
    margins: list[float | None]
    vowel_indices: tuple[int, ...] = ()  # позиции этих гласных в выводе реплики — по одной на ``vowel_tokens``
    acute: tuple[float | None, ...] = ()  # log-шансы ударного токена тех же гласных; пусто, если в словаре нет ударных токенов
    aligned: tuple[int, ...] = ()  # позиции в слове выровненных гласных — по одной на ``vowel_tokens``; пусто — все гласные слова на месте либо оставшиеся неотличимы


def _homograph(letters: str, dictionary: Any) -> bool:
    entry = dictionary.lookup(letters) if dictionary is not None else None
    return bool(entry and entry.homograph)


def utterance_words(output: Output, resolved: ResolvedText, costs: align.CostModel, dictionary: Any = None, utterance: str = "") -> list[WordScore]:
    """Слова с ≥2 гласными из разрешённого текста и их выходные гласные; пусто, если текст отвергнут."""
    if not resolved.ok or not resolved.letters_only:
        return []
    tokens = output.tokens
    base_tokens = [inventory.base_form(token) for token in tokens]
    text_vowels = labels.text_vowels(resolved)
    positions = labels.vowel_positions(base_tokens)
    alignment = align.align_vowels(text_vowels, [base_tokens[position] for position in positions], costs, labels.vowel_context(resolved), labels.vowel_neighbors(base_tokens))
    has_unk = inventory.UNK in tokens
    scores: list[WordScore] = []
    start = 0
    for word in resolved.words:
        if word.foreign:
            continue
        group = range(start, start + len(word.stress))
        start += len(word.stress)
        if len(word.stress) < 2:
            continue
        pairs = [alignment.pairs[index] for index in group]
        if has_unk:
            status = "unk"
        elif any(pair is None for pair in pairs):
            status = "unaligned"
        elif any(index in alignment.ambiguous for index in group):
            status = "ambiguous"
        else:
            status = "ok"
        indices = [positions[pair] for pair in pairs if pair is not None]
        kept = [index for index, pair in enumerate(pairs) if pair is not None]
        # Какой-то гласной в выводе нет: позиции остальных в слове нужно сохранить, иначе первая
        # гласная после пропуска сдвигается на одну назад. Если оставшиеся неотличимы друг от друга
        # (две одинаковые буквы выданы одной гласной), решения по ним невозможны.
        aligned = () if len(kept) == len(pairs) or any(index in alignment.ambiguous for index in kept) else tuple(kept)
        scores.append(WordScore(
            utterance,
            word.letters,
            word.stress.index(True),
            len(word.stress),
            word.source,
            _homograph(word.letters, dictionary),
            status,
            [base_tokens[index] for index in indices],
            [inventory.is_stressed(tokens[index]) for index in indices],
            [output.first_lp[index] for index in indices],
            [output.margins[index] for index in indices],
            tuple(indices),
            tuple(output.acute[index] for index in indices) if output.acute is not None else (),
            aligned,
        ))
    return scores


def decide_stress(stressed: Sequence[bool], first_lp: Sequence[float | None], margins: Sequence[float | None], strict: bool) -> int | None:
    """Правило ``stress`` на свидетельствах гласных слова: номер ударной гласной либо отказ.

    Строгое решение — единственный ударный токен; принудительное — гласная с наибольшим
    запасом ударения (``margins``). ``None`` в ``margins`` — гласная без двойника или без
    своего токена — кандидатами не бывают. Запас меньше ``MARGIN_TIE`` — не свидетельство
    (строки двойников у инициализации расходятся только на float-шум): такие запасы считаются
    равными, и побеждает гласная с большим log-prob — как в эвристике базовой модели.
    """
    candidates = [index for index, flag in enumerate(stressed) if flag]
    if strict:
        return candidates[0] if len(candidates) == 1 else None
    ranked = [index for index, margin in enumerate(margins) if margin is not None]
    return max(ranked, key=lambda index: (margins[index] if abs(margins[index]) >= MARGIN_TIE else 0.0, first_lp[index])) if ranked else None


def decide(score: WordScore, family: str, strict: bool) -> int | None:
    """Позиция ударения (с нуля) в слове либо отказ; ``strict`` — только однозначные случаи.

    У невыровненного слова решение считается по выровненным гласным и переводится в позицию
    слова; если оставшиеся гласные неотличимы (``aligned`` пусто при статусе ``unaligned``) — отказ.
    """
    if score.status == "unaligned" and not score.aligned:
        return None
    position = _best(score, family, strict)
    return score.aligned[position] if position is not None and score.aligned else position


def _best(score: WordScore, family: str, strict: bool) -> int | None:
    """Лучший номер среди гласных списка ``vowel_tokens`` либо отказ."""
    if family == "stress":
        return decide_stress(score.stressed, score.first_lp, score.margins, strict)
    flags = [token in inventory.FULL_VOWELS for token in score.vowel_tokens]
    candidates = [index for index, flag in enumerate(flags) if flag]
    if strict:
        return candidates[0] if len(candidates) == 1 else None
    return max(candidates, key=lambda index: score.first_lp[index]) if candidates else None


def wilson_interval(correct: int, total: int, z: float = Z) -> tuple[float | None, float | None]:
    """95% интервал Wilson доли верных решений; без решений — ``(None, None)``."""
    if total <= 0:
        return None, None
    return 1.0 - policy.wilson_upper_bound(total - correct, total, z), policy.wilson_upper_bound(correct, total, z)


def rate(correct: int, decisions: int) -> dict[str, Any]:
    low, high = wilson_interval(correct, decisions)
    return {
        "correct": correct,
        "decisions": decisions,
        "accuracy": round(correct / decisions, 4) if decisions else None,
        "wilson_low": round(low, 4) if low is not None else None,
        "wilson_high": round(high, 4) if high is not None else None,
    }


def _decided(scores: Sequence[WordScore], family: str, strict: bool) -> dict[str, Any]:
    decisions = [decide(score, family, strict) for score in scores]
    return rate(sum(decision == score.gold for decision, score in zip(decisions, scores) if decision is not None), sum(decision is not None for decision in decisions))


def family_metrics(scores: Sequence[WordScore], family: str) -> dict[str, Any]:
    """Строгие решения (со своим покрытием) и принудительные — на словах с однозначным выравниванием."""
    strict = _decided(scores, family, strict=True)
    return {
        "words": len(scores),
        "strict": {**strict, "coverage": round(strict["decisions"] / len(scores), 4) if scores else None},
        "forced": _decided(scores, family, strict=False),
    }


def system_summary(scores: Sequence[WordScore]) -> dict[str, Any]:
    """Оценка одной системы на всех словах: причины исключения и оба семейства правил."""
    aligned = [score for score in scores if score.status == "ok"]
    return {
        "words": len(scores),
        "status": dict(sorted(Counter(score.status for score in scores).items())),
        "heuristic": family_metrics(aligned, "heuristic"),
        "stress": family_metrics(aligned, "stress"),
        "stressed_vowels": sum(sum(score.stressed) for score in scores),
    }


def _paired(base: Sequence[WordScore], other: Sequence[WordScore], strict: bool, base_family: str, other_family: str) -> dict[str, Any]:
    """На словах, где решают обе модели: точность каждой и парные исходы."""
    both = [(one, two) for one, two in zip(base, other) if decide(one, base_family, strict) is not None and decide(two, other_family, strict) is not None]
    outcomes: Counter[str] = Counter()
    for one, two in both:
        first = decide(one, base_family, strict) == one.gold
        second = decide(two, other_family, strict) == two.gold
        outcomes["both_correct" if first and second else "base_only_correct" if first else "other_only_correct" if second else "both_wrong"] += 1
    return {
        "words": len(both),
        "base": rate(sum(decide(one, base_family, strict) == one.gold for one, _ in both), len(both)),
        "other": rate(sum(decide(two, other_family, strict) == two.gold for _, two in both), len(both)),
        **{key: outcomes[key] for key in ("both_correct", "base_only_correct", "other_only_correct", "both_wrong")},
    }


def gate(forced: dict[str, Any], min_words: int = MIN_GATE_WORDS) -> dict[str, Any]:
    """Ворота G3: принудительная точность дообученной модели выше базы, интервалы Wilson не пересекаются."""
    base, other = forced["base"], forced["other"]
    if forced["words"] < min_words or base["accuracy"] is None or other["accuracy"] is None:
        return {"verdict": "UNKNOWN", "non_overlapping": None, "improvement": None}
    non_overlapping = other["wilson_low"] > base["wilson_high"]
    return {"verdict": "PASS" if non_overlapping else "FAIL", "non_overlapping": non_overlapping, "improvement": round(other["accuracy"] - base["accuracy"], 4)}


def _breakdown(pairs: Sequence[tuple[WordScore, WordScore]], key: Callable[[WordScore], str], base_family: str, other_family: str) -> dict[str, Any]:
    groups: dict[str, list[tuple[WordScore, WordScore]]] = {}
    for pair in pairs:
        groups.setdefault(key(pair[0]), []).append(pair)
    return {
        name: {
            "words": len(group),
            "strict": _paired([one for one, _ in group], [two for _, two in group], strict=True, base_family=base_family, other_family=other_family),
            "forced": _paired([one for one, _ in group], [two for _, two in group], strict=False, base_family=base_family, other_family=other_family),
        }
        for name, group in sorted(groups.items())
    }


def compare(
    base: Sequence[WordScore],
    other: Sequence[WordScore],
    seen: frozenset[str] | set[str] = frozenset(),
    min_words: int = MIN_GATE_WORDS,
    examples: int = ERROR_EXAMPLES,
    *,
    base_family: str = "heuristic",
    other_family: str = "stress",
) -> dict[str, Any]:
    """Парное сравнение двух систем на общих словах.

    По умолчанию базовая модель решает эвристикой «полная гласная = ударная», дообученная —
    ударными токенами. Для сравнения двух дообученных (этап 4 против этапа 3) обе задаются
    семейством ``stress``.
    ``seen`` — словоформы обучающего сплита: разрез «встречавшиеся / незнакомые».
    """
    if len(base) != len(other) or any(one.utterance != two.utterance or one.word != two.word or one.gold != two.gold for one, two in zip(base, other)):
        raise ValueError("Списки слов не совпадают: сравнивать можно только оценки одних и тех же реплик")
    pairs = [(one, two) for one, two in zip(base, other) if one.status == "ok" and two.status == "ok"]
    base_scores = [one for one, _ in pairs]
    other_scores = [two for _, two in pairs]
    forced = _paired(base_scores, other_scores, strict=False, base_family=base_family, other_family=other_family)
    errors: list[dict[str, Any]] = []
    for one, two in pairs:
        decision = decide(two, other_family, strict=False)
        if decision is not None and decision != two.gold and len(errors) < examples:
            errors.append({
                "utterance": two.utterance,
                "word": two.word,
                "gold": two.gold,
                "base": decide(one, base_family, strict=False),
                "other": decision,
                "base_vowels": one.vowel_tokens,
                "other_vowels": two.vowel_tokens,
            })
    return {
        "words": len(base),
        "common": len(pairs),
        "excluded": {
            "base": dict(sorted(Counter(one.status for one, _ in zip(base, other) if one.status != "ok").items())),
            "other": dict(sorted(Counter(two.status for one, two in zip(base, other) if one.status == "ok" and two.status != "ok").items())),
        },
        "base_heuristic": family_metrics(base_scores, base_family),
        "other_stress": family_metrics(other_scores, other_family),
        "paired": {"strict": _paired(base_scores, other_scores, strict=True, base_family=base_family, other_family=other_family), "forced": forced},
        "gate": gate(forced, min_words),
        "by_seen": _breakdown(pairs, lambda score: "seen" if score.word in seen else "unseen", base_family, other_family),
        "by_n_vowels": _breakdown(pairs, lambda score: str(score.n_vowels) if score.n_vowels < 4 else "4+", base_family, other_family),
        "by_homograph": _breakdown(pairs, lambda score: "homograph" if score.homograph else "plain", base_family, other_family),
        "errors": errors,
    }


def word_variants(word: str, surface: Sequence[str], stressed: bool) -> list[list[str]]:
    """Две гипотезы гласных двухгласного слова: ударение на первой или на второй гласной.

    Гласные берутся по правилам редукции (:func:`russian.two_stress_hypotheses`); при
    ``stressed`` ударная гласная обозначена ударным токеном, как его выдаёт дообученная модель.
    """
    variants = [list(variant) for variant in two_stress_hypotheses(word.lower(), list(surface))]
    if stressed:
        positions = [index for index, token in enumerate(surface) if token in VOWEL_TOKENS]
        for stress_index, variant in enumerate(variants):
            variant[positions[stress_index]] = inventory.stressed(variant[positions[stress_index]])
    return variants


def acute_sample(score: WordScore) -> float | None:
    """Разность log-шансов ударного токена первой и второй гласной двухгласного слова; ``None`` — слово не выровнено или в словаре нет ударных токенов."""
    acute = score.acute
    if score.status != "ok" or score.n_vowels != 2 or len(acute) != 2 or any(value is None for value in acute):
        return None
    return acute[0] - acute[1]


def forward_sample(tokens: Sequence[str], score: WordScore, log_probs: np.ndarray, token_to_id: dict[str, int], blank_id: int, stressed: bool = False) -> float:
    """Разность CTC-forward двух полных гипотез реплики: ударение слова (ровно 2 гласные) на первой минус на второй.

    В обеих гипотезах меняются только токены этих двух гласных; остальной вывод модели,
    включая ударные знаки дообученной, остаётся как выдан.
    """
    if score.status != "ok" or score.n_vowels != 2 or len(score.vowel_indices) != 2:
        raise ValueError("Нужны ровно две выровненные гласные")
    first, second = score.vowel_indices
    hypotheses = []
    for variant in word_variants(score.word, [inventory.base_form(tokens[first]), inventory.base_form(tokens[second])], stressed):
        hypothesis = list(tokens)
        hypothesis[first], hypothesis[second] = variant
        hypotheses.append([token_to_id[token] for token in hypothesis])
    return ctc_forward_score(log_probs, hypotheses[0], blank_id) - ctc_forward_score(log_probs, hypotheses[1], blank_id)


def pair_metrics(samples: Sequence[tuple[float, int]]) -> dict[str, Any]:
    """AUC оценки (положительная — первая гласная) и точность при нулевом пороге с интервалом Wilson."""
    if any(not np.isfinite(score) for score, _ in samples):
        raise ValueError("Оценка пары должна быть конечной")
    positives = [score for score, gold in samples if gold == 0]
    negatives = [score for score, gold in samples if gold == 1]
    auc = None
    if positives and negatives:
        won = sum(1.0 if positive > negative else 0.5 if positive == negative else 0.0 for positive in positives for negative in negatives)
        auc = round(won / (len(positives) * len(negatives)), 4)
    decided = [(score, gold) for score, gold in samples if score != 0.0]  # нулевой запас — не решение
    return {"words": len(samples), "auc": auc, "at_zero": rate(sum((score > 0) == (gold == 0) for score, gold in decided), len(decided))}


def policy_report(
    calibration: Sequence[tuple[float, int]],
    validation: dict[str, Sequence[tuple[float, int]]],
    risk_limit: float,
    source: str,
) -> dict[str, Any]:
    """Порог отказа, калиброванный на ``calibration``, и доказан ли риск на каждом проверочном сплите.

    Без доказательства на калибровке политика остаётся UNKNOWN-first: на проверке нет ни одного решения.
    """
    calibrated = policy.calibrate_policy(calibration, risk_limit, source=source)
    checks = {}
    for name, samples in validation.items():
        outcome = policy.apply_policy(samples, calibrated.policy)
        outcome["proven"] = None if outcome["risk_wilson_high"] is None else outcome["risk_wilson_high"] <= risk_limit
        checks[name] = outcome
    return {
        "risk_limit": risk_limit,
        "threshold": calibrated.policy.threshold if calibrated.policy.calibrated else None,
        "calibrated": calibrated.policy.calibrated,
        "calibration": {"split": source, **policy.apply_policy(calibration, calibrated.policy)},
        "validation": checks,
    }


def _rule_outcome(scores: Sequence[WordScore], family: str, decided: bool) -> dict[str, Any]:
    """Решения строгого правила на словах: невыровненные слова — отказы; без доказанной калибровки решений нет."""
    aligned = [score for score in scores if decided and score.status == "ok"]
    decisions = [decide(score, family, strict=True) for score in aligned]
    count = sum(decision is not None for decision in decisions)
    errors = sum(decision is not None and decision != score.gold for decision, score in zip(decisions, aligned))
    return {
        "words": len(scores),
        "decisions": count,
        "errors": errors,
        "coverage": count / len(scores) if scores else 0.0,
        "risk": errors / count if count else None,
        "risk_wilson_high": policy.wilson_upper_bound(errors, count) if count else None,
    }


def rule_report(
    calibration: Sequence[WordScore],
    validation: dict[str, Sequence[WordScore]],
    family: str,
    risk_limit: float,
    source: str,
) -> dict[str, Any]:
    """Строгое правило семейства ``family`` без порога: доказан ли риск его решений на ``calibration`` и на каждом проверочном сплите.

    Правило то же, что в оценке и в API (:func:`decide`, ``strict=True``). Без доказательства
    на калибровке политика остаётся UNKNOWN-first: на проверке нет ни одного решения.
    """
    if family not in FAMILIES:
        raise ValueError(f"Неизвестное семейство правил: {family!r}")
    measured = _rule_outcome(calibration, family, decided=True)
    calibrated = measured["decisions"] > 0 and measured["risk_wilson_high"] <= risk_limit
    checks = {}
    for name, samples in validation.items():
        outcome = _rule_outcome(samples, family, decided=calibrated)
        outcome["proven"] = None if outcome["risk_wilson_high"] is None else outcome["risk_wilson_high"] <= risk_limit
        checks[name] = outcome
    return {"family": family, "risk_limit": risk_limit, "calibrated": calibrated, "calibration": {"split": source, **measured}, "validation": checks}


def levenshtein_align(reference: Sequence[Any], hypothesis: Sequence[Any]) -> tuple[int, list[tuple[int | None, int | None]]]:
    """Расстояние и пары индексов (None — вставка/удаление); при равенстве цен — совпадение, удаление, вставка."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    distance = [[0] * cols for _ in range(rows)]
    for row in range(1, rows):
        distance[row][0] = row
    for col in range(1, cols):
        distance[0][col] = col
    for row in range(1, rows):
        for col in range(1, cols):
            distance[row][col] = min(
                distance[row - 1][col - 1] + (reference[row - 1] != hypothesis[col - 1]),
                distance[row - 1][col] + 1,
                distance[row][col - 1] + 1,
            )
    pairs: list[tuple[int | None, int | None]] = []
    row, col = rows - 1, cols - 1
    while row or col:
        if row and col and distance[row][col] == distance[row - 1][col - 1] + (reference[row - 1] != hypothesis[col - 1]):
            pairs.append((row - 1, col - 1))
            row, col = row - 1, col - 1
        elif row and distance[row][col] == distance[row - 1][col] + 1:
            pairs.append((row - 1, None))
            row -= 1
        else:
            pairs.append((None, col - 1))
            col -= 1
    return distance[-1][-1], pairs[::-1]


def _plain(symbols: Sequence[str]) -> list[str]:
    return [inventory.base_form(symbol) for symbol in symbols]


def _words(symbols: Sequence[str]) -> list[str]:
    return [word for word in "".join(_plain(symbols)).split(inventory.WORD_BOUNDARY) if word]


def letter_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, int]:
    """Счётчики реплики для буквенной головы; символы — буквы (ударная — отдельный символ) и ``|``.

    Ударная буква проверяется только в многосложном слове и только если в гипотезе на её месте
    та же буква: так ошибки ударения не смешиваются с ошибками распознавания букв.
    """
    errors, pairs = levenshtein_align(reference, hypothesis)
    starts = [0] + [index + 1 for index, symbol in enumerate(reference) if symbol == inventory.WORD_BOUNDARY]
    ends = [index for index, symbol in enumerate(reference) if symbol == inventory.WORD_BOUNDARY] + [len(reference)]
    checked: set[int] = set()
    for start, end in zip(starts, ends):
        if sum(symbol in VOWELS for symbol in _plain(reference[start:end])) >= 2:
            checked.update(index for index in range(start, end) if inventory.is_stressed(reference[index]))
    counts = {
        "symbols": len(reference),
        "errors_stress": errors,
        "errors_plain": levenshtein_align(_plain(reference), _plain(hypothesis))[0],
        "words": len(_words(reference)),
        "word_errors": levenshtein_align(_words(reference), _words(hypothesis))[0],
        "stressed_checked": 0,
        "stressed_correct": 0,
        "stressed_predicted": 0,
        "stressed_false": 0,
    }
    for i, j in pairs:
        if i is not None and i in checked:
            counts["stressed_checked"] += 1
            counts["stressed_correct"] += j is not None and hypothesis[j] == reference[i]
        if j is not None and inventory.is_stressed(hypothesis[j]):
            counts["stressed_predicted"] += 1
            counts["stressed_false"] += i is None or reference[i] != hypothesis[j]
    return counts


def letter_metrics(counts: Sequence[dict[str, int]]) -> dict[str, Any]:
    """CER (с ударными буквами и без), WER и точность ударных букв в многосложных словах."""
    keys = ("symbols", "errors_stress", "errors_plain", "words", "word_errors", "stressed_checked", "stressed_correct", "stressed_predicted", "stressed_false")
    totals = {key: sum(count.get(key, 0) for count in counts) for key in keys}
    return {
        "symbols": totals["symbols"],
        "cer": round(totals["errors_plain"] / totals["symbols"], 4) if totals["symbols"] else None,
        "cer_stress": round(totals["errors_stress"] / totals["symbols"], 4) if totals["symbols"] else None,
        "wer": round(totals["word_errors"] / totals["words"], 4) if totals["words"] else None,
        "stress_recall": round(totals["stressed_correct"] / totals["stressed_checked"], 4) if totals["stressed_checked"] else None,
        "stress_precision": round((totals["stressed_predicted"] - totals["stressed_false"]) / totals["stressed_predicted"], 4) if totals["stressed_predicted"] else None,
    }


def token_class(token: str) -> str:
    token = inventory.base_form(token)  # ударная гласная — та же гласная
    if token in inventory.REDUCED_VOWELS:
        return "vowel_reduced"
    if token in inventory.FULL_VOWELS:
        return "vowel_full"
    if token == inventory.WORD_BOUNDARY:
        return "boundary"
    if token == inventory.UNK:
        return "unk"
    return "consonant"


def drift_counts(base_tokens: Sequence[str], other_tokens: Sequence[str]) -> dict[str, int]:
    """Разница вывода двух моделей (без ударных знаков с обеих сторон): расстояние и замены по классам."""
    base_tokens = _plain(base_tokens)
    other = _plain(other_tokens)
    distance, pairs = levenshtein_align(base_tokens, other)
    counts = {"distance": distance, "base_tokens": len(base_tokens), "insertions": 0, "deletions": 0}
    for name in CLASSES:  # все ключи на месте — отчёт имеет устойчивую схему
        counts[f"base_{name}"] = 0
        counts[f"sub_{name}"] = 0
    for token in base_tokens:
        counts[f"base_{token_class(token)}"] += 1
    for i, j in pairs:
        if i is None:
            counts["insertions"] += 1
        elif j is None:
            counts["deletions"] += 1
        elif base_tokens[i] != other[j]:
            counts[f"sub_{token_class(base_tokens[i])}"] += 1
    return counts


def drift_metrics(counts: Sequence[dict[str, int]]) -> dict[str, Any]:
    """Доля изменённых токенов и частота замен по классам базовых токенов."""
    base_total = sum(count.get("base_tokens", 0) for count in counts)
    distance = sum(count["distance"] for count in counts)
    return {
        "base_tokens": base_total,
        "distance": distance,
        "per": round(distance / base_total, 4) if base_total else None,
        "insertions": sum(count.get("insertions", 0) for count in counts),
        "deletions": sum(count.get("deletions", 0) for count in counts),
        "substitution_rate": {
            name: round(
                sum(count.get(f"sub_{name}", 0) for count in counts) / sum(count.get(f"base_{name}", 0) for count in counts),
                4,
            ) if sum(count.get(f"base_{name}", 0) for count in counts) else None
            for name in CLASSES
        },
    }
