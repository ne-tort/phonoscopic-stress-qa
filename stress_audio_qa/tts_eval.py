"""Оценка анализатора ударения на TTS-корпусах: средние предложения, краевые случаи, пары.

Эталон клипа — размеченный текст, который отправили в синтез (метка U+0301 после ударной
гласной, ``ё`` без метки; старые пробы corpus-v2 — апостроф после гласной или заглавная
ударная гласная — приводятся к U+0301). Для омографа метка может расходиться со словарём —
это не ошибка разметки: анализатор проверяют против того, что модель должна была произнести.
Слово без метки добирает ударение из словаря (передаётся в оценку), многосложное слово,
которое не разрешено ни меткой, ни ``ё``, ни однозначной записью словаря, — отказ
``unresolved`` / ``homograph``: клип не оценивается. С ``partial=True`` такие слова
не отвергают клип: они остаются для выравнивания, но не входят в точность (``unmarked``).

Каждое многосложное слово клипа — отдельное решение. Три системы решают на одних клипах:
телефонная голова (ударные токены), буквенная голова и эвристика базовой модели «полная
гласная = ударная». Выравнивание текста на выход телефонной головы — по гласным с ценами из
аудита базы; слово, где какая-то гласная не выровнена или выровнена неоднозначно, остаётся в
отчёте как ``unaligned`` / ``ambiguous`` и не выпадает молча. Буквенная голова выравнивается
по буквам всей реплики, поэтому слипшиеся («квершине») и разорванные слова её не ломают.

Наборы (``average``, ``edge``, ``pair``) и голоса сводятся раздельно: средний результат не
должен маскировать краевые отказы. Пары «одна рамка — две метки» показывают, слышит ли
анализатор разницу между двумя произнесениями одного слова.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from stress_audio_qa import evaluation, inference, inventory
from stress_audio_qa.align import CostModel
from stress_audio_qa.inference import Transcription, Vowel
from stress_audio_qa.text_stress import ACUTE, VOWELS, ResolvedText, ResolvedWord, Word, parse_text

TAG = re.compile(r"<[^<>]*>")  # теги промпта (<|speaker:0|>, <emphasis>) — не часть текста
APOSTROPHE = re.compile(r"(?<=[аеёиоуыэюя])['´`]")  # апостроф после гласной — та же метка, что U+0301
CAPITAL = re.compile(r"(?<=[а-яё])[АЕЁИОУЫЭЮЯ](?![а-яё]*[А-ЯЁ])")  # заглавная ударная гласная внутри строчного слова
DECISIONS = ("phone_strict", "phone_forced", "letter_strict", "letter_forced", "heuristic_strict", "heuristic_forced")
PRIMARY = "phone_forced"


@dataclass(frozen=True)
class Clip:
    """Один синтезированный клип с отправленным текстом и его положением в корпусе."""

    clip_id: str
    corpus: str
    voice: str
    text: str
    audio: Path
    set: str = "unsplit"  # average | edge | pair | …
    group: str = ""  # группа пары: одинаковая рамка, разные метки
    target: str = ""  # целевое слово клипа (пусто — все слова рядовые)
    seed: int | None = None


@dataclass(frozen=True)
class WordResult:
    """Решения одного многосложного слова клипа; ``None`` — отказ или слово не выровнено."""

    clip_id: str
    corpus: str
    word: str
    expected: int
    n_vowels: int = 0
    voice: str = ""
    set: str = "unsplit"
    group: str = ""
    target: bool = False
    status: str = "ok"  # выравнивание телефонной головы: ok | unaligned | ambiguous | unk
    letter_status: str = "ok"  # выравнивание буквенной головы: ok | unaligned
    output_word: str = ""  # как слово напечатала буквенная голова (« + » — разорвано)
    vowel_tokens: tuple[str, ...] = ()
    stressed: tuple[bool, ...] = ()
    phone_strict: int | None = None
    phone_forced: int | None = None
    letter_strict: int | None = None
    letter_forced: int | None = None
    heuristic_strict: int | None = None
    heuristic_forced: int | None = None
    confidence: float | None = None  # acute[0] − acute[1] у слов ровно из двух гласных
    evaluable: bool = True  # False — у слова не было метки/словарного чтения, оно не входит в точность

    @property
    def phone_correct(self) -> bool | None:
        return None if self.phone_forced is None else self.phone_forced == self.expected

    @property
    def letter_correct(self) -> bool | None:
        return None if self.letter_forced is None else self.letter_forced == self.expected


@dataclass(frozen=True)
class ClipResult:
    clip: Clip
    status: str  # ok | причина отказа эталона
    words: tuple[WordResult, ...]
    transcript: str  # буквенная голова: текст с её ударениями


def normalize_marks(text: str) -> str:
    """Старые обозначения corpus-v2 к U+0301: ``бро'ня`` и ``дОма`` → ``бро́ня``, ``до́ма``.

    Заглавная буква в начале слова — обычная прописная («Он»), меткой считается только
    заглавная гласная внутри строчного слова.
    """
    return CAPITAL.sub(lambda match: match.group(0).lower() + ACUTE, APOSTROPHE.sub(ACUTE, text))


def load_corpus_v2(path: Path) -> list[Clip]:
    """Записи corpus-v2-combined.json: ``marked_text`` с U+0301 (старые пробы — апостроф или заглавная), группа — целевое слово, голос — индекс."""
    clips = []
    for record in json.loads(path.read_text(encoding="utf-8")):
        if record.get("status", "OK") != "OK":
            continue
        voice = record.get("voice_index", record.get("voice_id", "?"))
        clips.append(Clip(
            str(record["id"]), str(record.get("source", "corpus-v2")), str(voice), normalize_marks(record["marked_text"]), Path(record["audio"]),
            "pair", str(record.get("group", "")), str(record.get("target_word", "")), record.get("seed"),
        ))
    return clips


def load_generated(output_dir: Path, plan_path: Path | None = None) -> list[Clip]:
    """Каталог generate_tts_corpus.py: ``manifest.json`` с готовыми клипами и план с наборами и парами."""
    plan = json.loads((plan_path or output_dir / "plan.json").read_text(encoding="utf-8"))
    items = {item["id"]: item for item in plan["items"]}
    clips = []
    for row in json.loads((output_dir / "manifest.json").read_text(encoding="utf-8")):
        if row.get("status") != "OK":
            continue
        item = items[row["item_id"]]
        clips.append(Clip(
            str(row["id"]), str(plan["namespace"]), str(row["voice_index"]), row["text"], Path(row["audio"]),
            str(row["set"]), str(item.get("pair", "")), str(item.get("target", "")), row.get("seed"),
        ))
    return clips


def reference(text: str, dictionary: Any = None, partial: bool = False) -> ResolvedText:
    """Эталон клипа — отправленный текст: метка U+0301 и ``ё``; многосложное слово без метки — отказ ``unresolved``.

    Словарь только дополняет слова без метки (неразмеченная рамка пары) и никогда не отменяет
    метку: для омографа отправленная метка — то, что синтезатор должен был произнести. Словарь
    с несколькими позициями или омограф без метки — отказ ``homograph``.

    ``partial=True`` не отвергает клип из-за неразмеченного слова: такое слово остаётся в
    тексте для выравнивания, но получает источник ``unmarked`` и не входит в точность. Клип
    отвергается, если неразмеченными оказались все многосложные слова, а также при испорченной
    метке (``bad_mark``/``multi_mark``).
    """
    resolved: list[ResolvedWord] = []
    problems: list[tuple[str, str]] = []
    status = "ok"
    letters_only = True
    evaluable = 0

    def fail(word: Word, reason: str) -> None:
        nonlocal status
        problems.append((word.letters, reason))
        if status == "ok":
            status = reason

    for word in parse_text(TAG.sub("", text)):
        if word.foreign:
            letters_only = False
            resolved.append(ResolvedWord(word.letters, (), "foreign", True))
        elif word.bad_mark:
            fail(word, "bad_mark")
            resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
        elif "ё" in word.letters:
            resolved.append(ResolvedWord(word.letters, tuple(char == "ё" for char in word.letters if char in VOWELS), "yo"))
            evaluable += word.n_vowels >= 2
        elif sum(word.marks) == 1:
            resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
            evaluable += word.n_vowels >= 2
        elif sum(word.marks) > 1:
            fail(word, "multi_mark")
            resolved.append(ResolvedWord(word.letters, tuple(word.marks), "corpus"))
        elif word.n_vowels <= 1:
            resolved.append(ResolvedWord(word.letters, (False,) * word.n_vowels, "unmarked"))
        else:
            entry = dictionary.lookup(word.letters) if dictionary is not None else None
            if entry is not None and not entry.homograph and len(entry.positions) == 1:
                stress = [False] * word.n_vowels
                stress[entry.positions[0]] = True
                resolved.append(ResolvedWord(word.letters, tuple(stress), "dictionary"))
                evaluable += 1
            else:
                reason = "homograph" if entry is not None else "unresolved"
                problems.append((word.letters, reason))
                if partial:
                    # Неразмеченное слово не отвергает клип: заглушка для выравнивания, в точность не входит.
                    resolved.append(ResolvedWord(word.letters, (True,) + (False,) * (word.n_vowels - 1), "unmarked"))
                else:
                    if status == "ok":
                        status = reason
                    resolved.append(ResolvedWord(word.letters, (False,) * word.n_vowels, "none"))
    if partial and status == "ok" and not evaluable:
        status = "unmarked"
    return ResolvedText(tuple(resolved), status, tuple(problems), letters_only)


def letter_bases(token: str) -> list[str]:
    """Буквы слова на выходе буквенной головы без знаков ударения (пустая строка — не буква и не гласная)."""
    return [base for char in token if (base := inventory.base_form(char))]


def output_letters(transcription: Transcription) -> tuple[str, list[Vowel | None], list[str]]:
    """Выход буквенной головы одной строкой: буквы, свидетельства её гласных (по индексу буквы) и слова как напечатаны."""
    letters: list[str] = []
    vowels: list[Vowel | None] = []
    shown = transcription.text.split(" ")
    index = 0
    for token in shown:
        bases = letter_bases(token)
        word = None
        if sum(base in VOWELS for base in bases) >= 2:
            word = transcription.words[index]
            index += 1
            if word.letters != "".join(bases):
                raise ValueError(f"Буквенная голова: «{word.letters}» против «{token}»")
        position = 0
        for base in bases:
            letters.append(base)
            if base in VOWELS and word is not None:
                vowels.append(word.vowels[position])
                position += 1
            else:
                vowels.append(None)
    return "".join(letters), vowels, shown


def letter_matches(resolved: ResolvedText, transcription: Transcription) -> list[tuple[str, list[Vowel], str]]:
    """Для каждого оцениваемого слова — статус выравнивания с выходом буквенной головы, его гласные и накрытый текст.

    Гласная буква слова должна совпасть с какой-либо гласной выхода (замена ``о``→``а`` — та же
    позиция), а число гласных выхода внутри слова — с числом гласных слова: вставленная или
    пропавшая гласная делает решение буквенной головы невозможным.
    """

    letters, vowels, shown = output_letters(transcription)
    _, pairs = evaluation.levenshtein_align("".join(word.letters for word in resolved.words), letters)
    output_of = {i: j for i, j in pairs if i is not None and j is not None}
    matches: list[tuple[str, list[Vowel], str]] = []
    owner_of: list[int] = []
    for owner, token in enumerate(shown):
        owner_of.extend([owner] * len(letter_bases(token)))
    start = 0
    for word in resolved.words:
        end = start + len(word.letters)
        if word.foreign or len(word.stress) < 2:
            start = end
            continue
        chosen: list[Vowel] = []
        slots: list[int] = []
        for offset, char in enumerate(word.letters):
            if char not in VOWELS:
                continue
            index = output_of.get(start + offset)
            if index is None or vowels[index] is None:
                break
            chosen.append(vowels[index])
            slots.append(index)
        status = "ok"
        if len(chosen) != len(word.stress) or sum(other is not None for other in vowels[slots[0] : slots[-1] + 1]) != len(word.stress):
            status = "unaligned"
        covered = " + ".join(shown[owner_of[slots[0]] : owner_of[slots[-1]] + 1]) if slots else ""
        matches.append((status, chosen, covered))
        start = end
    return matches


def letter_decision(vowels: list[Vowel], strict: bool) -> int | None:
    """Решение буквенной головы по гласным слова: номер ударной либо отказ.

    «ё» ударна и без знака — токена «ё́» в буквенном словаре нет. Принудительное решение:
    если хоть одна гласная отмечена, выбор идёт только среди отмеченных, иначе — гласная
    с наибольшим запасом ударения (как у телефонной головы).
    """
    flagged = [vowel.letter_stressed or vowel.letter == "ё" for vowel in vowels]
    first = [vowel.letter_first_lp for vowel in vowels]
    margins: list[float | None] = [vowel.letter_margin for vowel in vowels]
    if any(flagged):
        margins = [(0.0 if vowel.letter == "ё" else vowel.letter_margin) if flag else None for vowel, flag in zip(vowels, flagged, strict=True)]
    return evaluation.decide_stress(flagged, first, margins, strict=strict)


def build_words(clip: Clip, resolved: ResolvedText, scores: list[evaluation.WordScore], transcription: Transcription) -> list[WordResult]:
    """Решения трёх систем по каждому многосложному слову клипа на выходах обеих голов."""
    results = []
    for score, (letter_status, vowels, covered) in zip(scores, letter_matches(resolved, transcription), strict=True):
        strict = letter_decision(vowels, strict=True) if letter_status == "ok" else None
        forced = letter_decision(vowels, strict=False) if letter_status == "ok" else None
        confidence = None
        if len(score.acute) == 2 and all(value is not None for value in score.acute):
            confidence = score.acute[0] - score.acute[1]
        results.append(WordResult(
            clip.clip_id, clip.corpus, score.word, score.gold, score.n_vowels, clip.voice, clip.set, clip.group,
            bool(clip.target) and score.word == clip.target, score.status, letter_status, covered,
            tuple(score.vowel_tokens), tuple(score.stressed),
            evaluation.decide(score, "stress", strict=True), evaluation.decide(score, "stress", strict=False),
            strict, forced, evaluation.decide(score, "heuristic", strict=True), evaluation.decide(score, "heuristic", strict=False),
            confidence, score.source != "unmarked",
        ))
    return results


def score_clip(model: Any, phone_log_probs: Any, letter_log_probs: Any, clip: Clip, costs: CostModel, dictionary: Any = None, partial: bool = False) -> ClipResult:
    """Оценить один клип по log-softmax обеих голов (``inference.batch_head_log_probs``)."""
    resolved = reference(clip.text, dictionary, partial=partial)
    if not resolved.ok or not resolved.letters_only:
        return ClipResult(clip, resolved.status, (), "")
    output = evaluation.output_from_log_probs(phone_log_probs, model.phone_blank, model.extended_id_to_token)
    scores = evaluation.utterance_words(output, resolved, costs, dictionary, utterance=clip.clip_id)
    transcription = inference.transcribe_stress(model, phone_log_probs, letter_log_probs)
    return ClipResult(clip, "ok", tuple(build_words(clip, resolved, scores, transcription)), transcription.text)


def rate(results: list[WordResult], name: str) -> dict[str, Any]:
    """Точность решения ``name`` с интервалом Wilson и покрытием; отказы входят в знаменатель покрытия."""
    measured = [result for result in results if result.evaluable]
    decided = [result for result in measured if getattr(result, name) is not None]
    correct = sum(getattr(result, name) == result.expected for result in decided)
    return {"words": len(measured), **evaluation.rate(correct, len(decided)), "coverage": round(len(decided) / len(measured), 4) if measured else None}


def summary(results: list[WordResult]) -> dict[str, Any]:
    measured = [result for result in results if result.evaluable]
    return {
        "words": len(measured),
        "unmarked": len(results) - len(measured),
        "clips": len({result.clip_id for result in results}),
        "status": dict(sorted(Counter(result.status for result in results).items())),
        "letter_status": dict(sorted(Counter(result.letter_status for result in results).items())),
        "decisions": {name: rate(results, name) for name in DECISIONS},
    }


def position(result: WordResult) -> str:
    """Ударная гласная по положению в слове: first | middle | last."""
    if result.expected == 0:
        return "first"
    return "last" if result.expected == result.n_vowels - 1 else "middle"


def failures(results: list[WordResult], name: str = PRIMARY) -> list[dict[str, Any]]:
    """Слова с неверным решением или отказом основной системы — индикаторы для разбора."""
    rows = []
    for result in results:
        if not result.evaluable:
            continue
        decision = getattr(result, name)
        if decision is not None and decision == result.expected:
            continue
        rows.append({
            "kind": "abstained" if decision is None else "wrong",
            "decision": decision,
            **as_dict(result),
        })
    return sorted(rows, key=lambda row: (row["set"], row["word"], row["clip_id"]))


def as_dict(result: WordResult) -> dict[str, Any]:
    return {
        "clip_id": result.clip_id, "corpus": result.corpus, "set": result.set, "voice": result.voice, "group": result.group,
        "target": result.target, "word": result.word, "expected": result.expected, "n_vowels": result.n_vowels,
        "status": result.status, "letter_status": result.letter_status, "output_word": result.output_word,
        "vowel_tokens": list(result.vowel_tokens), "stressed": list(result.stressed),
        "phone_strict": result.phone_strict, "phone_forced": result.phone_forced,
        "letter_strict": result.letter_strict, "letter_forced": result.letter_forced,
        "heuristic_strict": result.heuristic_strict, "heuristic_forced": result.heuristic_forced,
        "confidence": result.confidence, "evaluable": result.evaluable,
    }


def _grouped(results: list[WordResult], key: Callable[[WordResult], Any]) -> dict[Any, list[WordResult]]:
    groups: dict[Any, list[WordResult]] = defaultdict(list)
    for result in results:
        groups[key(result)].append(result)
    return groups


def report(results: list[WordResult]) -> dict[str, Any]:
    """Сводка по всем словам и разрезам: набор, голос, набор × голос, длина слова, позиция ударения."""
    def by(key: Callable[[WordResult], Any]) -> dict[str, Any]:
        return {str(name): summary(group) for name, group in sorted(_grouped(results, key).items(), key=lambda item: str(item[0]))}

    return {
        "all": summary(results),
        "by_set": by(lambda result: result.set),
        "by_voice": by(lambda result: result.voice),
        "by_set_voice": {name: {str(voice): summary(group) for voice, group in sorted(_grouped(group, lambda result: result.voice).items(), key=lambda item: str(item[0]))} for name, group in sorted(_grouped(results, lambda result: result.set).items(), key=lambda item: str(item[0]))},
        "by_n_vowels": by(lambda result: result.n_vowels),
        "by_position": by(position),
        "by_target": by(lambda result: "target" if result.target else "other"),
        "pair_classes": pair_table(results),
        "failures": failures(results),
    }


PAIR_CLASSES = ("both_correct", "same_side0", "same_side1", "same_other", "one_correct_differ", "none_differ", "abstained", "incomplete")


def pair_classes(results: list[WordResult], name: str = PRIMARY) -> list[dict[str, Any]]:
    """Каждая пара «одна рамка — две метки» с исходом для разбора, кто ошибся — синтезатор или анализатор.

    ``both_correct`` — два клипа звучат по-разному, оба распознаны; ``same_side0`` / ``same_side1``
    — оба клипа звучат одинаково (как сторона 0 или 1): метку второго клипа синтезатор не выполнил
    либо анализатор не слышит разницы — решает прослушивание; ``one_correct_differ`` /
    ``none_differ`` — клипы различаются, но хотя бы один распознан неверно — кандидат на ошибку
    анализатора (или третье чтение у синтезатора); ``abstained`` — есть отказ; ``incomplete`` —
    у голоса нет двух сторон пары.
    """
    rows: list[dict[str, Any]] = []
    sides_of = _grouped([result for result in results if result.target and result.group], lambda result: (result.group, result.voice))
    for (group, voice), sides in sorted(sides_of.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        sides = sorted(sides, key=lambda side: side.expected)
        row: dict[str, Any] = {
            "group": group, "voice": voice, "word": sides[0].word, "expected": [side.expected for side in sides],
            "clips": [side.clip_id for side in sides], "decisions": [getattr(side, name) for side in sides],
        }
        if len(sides) != 2 or sides[0].expected == sides[1].expected:
            row["class"] = "incomplete"
        elif any(decision is None for decision in row["decisions"]):
            row["class"] = "abstained"
        else:
            first, second = row["decisions"]
            correct = (first == sides[0].expected, second == sides[1].expected)
            if all(correct):
                row["class"] = "both_correct"
            elif first == second:
                row["class"] = "same_side0" if correct[0] else "same_side1" if correct[1] else "same_other"
            else:
                row["class"] = "one_correct_differ" if any(correct) else "none_differ"
        rows.append(row)
    return rows


def pair_table(results: list[WordResult], name: str = PRIMARY) -> dict[str, Any]:
    """Исходы пар по всем голосам, по группам и по голосам: видно, у каких слов синтезатор не различает метки."""
    rows = pair_classes(results, name)

    def counts(key: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        return {str(value): {kind: sum(row["class"] == kind for row in group) for kind in PAIR_CLASSES if any(row["class"] == kind for row in group)} for value, group in sorted(_grouped(rows, key).items(), key=lambda item: str(item[0]))}

    return {"all": counts(lambda row: "pairs"), "by_group": counts(lambda row: row["group"]), "by_voice": counts(lambda row: row["voice"])}


def pair_report(results: list[WordResult], name: str = PRIMARY) -> dict[str, Any]:
    """Пары целевого слова «одна рамка — две метки» по голосам: оба верны / один / ни одного и слышима ли разница."""
    outcomes: Counter[str] = Counter({key: 0 for key in ("both_correct", "one_correct", "none_correct", "incomplete", "sides_abstained", "differ")})
    for sides in _grouped([result for result in results if result.target and result.group], lambda result: (result.group, result.voice)).values():
        if len(sides) != 2 or sides[0].expected == sides[1].expected:
            outcomes["incomplete"] += 1
            continue
        decisions = [getattr(side, name) for side in sides]
        correct = sum(decision is not None and decision == side.expected for decision, side in zip(decisions, sides))
        outcomes[("none", "one", "both")[correct] + "_correct"] += 1
        outcomes["sides_abstained"] += sum(decision is None for decision in decisions)
        outcomes["differ"] += None not in decisions and decisions[0] != decisions[1]
    return {"pairs": sum(outcomes[key] for key in ("both_correct", "one_correct", "none_correct")), **dict(sorted(outcomes.items()))}
