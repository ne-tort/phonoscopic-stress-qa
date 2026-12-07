"""Тесты оценки: сегменты, слова, решающие правила, интервалы, парное сравнение, буквы, дрейф."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import alignment, evaluation, inventory, policy  # noqa: E402
from stress_audio_qa.align import CostModel  # noqa: E402
from stress_audio_qa.ruaccent import RuAccent  # noqa: E402
from stress_audio_qa.text_stress import parse_text, resolve_stress  # noqa: E402

ACUTE = inventory.ACUTE
STRESSED_A = inventory.stressed("a")
STRESSED_O = inventory.stressed("o")


def costs() -> CostModel:
    """Как в test_align: у каждой буквы свой токен и частые редукции."""
    stressed = {"а": {"a": 80, "ɐ": 10, "ə": 10}, "о": {"o": 85, "ɐ": 8, "ə": 7}, "у": {"u": 90, "ʊ": 10}, "и": {"i": 90, "ɪ": 10}, "ы": {"ɨ": 90, "ɪ": 10}}
    unstressed = {"а": {"ə": 50, "ɐ": 40, "a": 10}, "о": {"ə": 50, "ɐ": 40, "o": 10}, "у": {"ʊ": 80, "u": 20}, "и": {"ɪ": 80, "i": 20}, "ы": {"ɪ": 80, "ɨ": 20}}
    return CostModel(stressed, unstressed, delta=0.35)


DICTIONARY = RuAccent.from_dicts({"мука": "м+ука"}, {"замок": ["з+амок", "зам+ок"]}, {})  # за́мок / замо́к


def words(text: str, tokens: list[str], first_lp=None, margins=None, acute=None, dictionary=DICTIONARY) -> list:
    """Выход модели (один токен — один сегмент) → оценки слов реплики."""
    output = evaluation.Output(list(tokens), list(first_lp or [0.0] * len(tokens)), list(margins or [None] * len(tokens)), None if acute is None else list(acute))
    resolved = resolve_stress(parse_text(text), dictionary)
    return evaluation.utterance_words(output, resolved, costs(), dictionary)


def score(word: str, gold: int, tokens: list[str], stressed=(), first_lp=None, margins=None, status="ok", utterance="u", homograph=False, indices=(), acute=(), aligned=()) -> evaluation.WordScore:
    count = len(tokens) if status == "ok" else len(tokens) + 1
    return evaluation.WordScore(
        utterance, word, gold, count, "corpus", homograph, status, list(tokens), [token in stressed or inventory.is_stressed(token) for token in tokens],
        list(first_lp or [0.0] * len(tokens)), list(margins if margins is not None else [None] * len(tokens)), tuple(indices), tuple(acute), tuple(aligned),
    )


def frame_log_probs(frames: list[str], vocab: list[str], other: float = 0.001) -> tuple[np.ndarray, dict[str, int]]:
    """Кадры с заданным argmax: этот токен с вероятностью 1 − other·(V − 1), остальные — other."""
    ids = {token: index for index, token in enumerate(vocab)}
    values = np.full((len(frames), len(vocab)), other, dtype=np.float64)
    for frame, token in enumerate(frames):
        values[frame, ids[token]] = 1.0 - other * (len(vocab) - 1)
    return np.log(values), ids


class SegmentsTest(unittest.TestCase):
    def test_runs_of_argmax_without_blank(self):
        # Словарь: 0 — blank, 1 — «a», 2 — «b»; кадры: a a blank b a a.
        log_probs = np.full((6, 3), -5.0)
        for frame, token in enumerate([1, 1, 0, 2, 1, 1]):
            log_probs[frame, token] = 0.0
        segments = evaluation.segments(log_probs, blank_id=0)
        self.assertEqual([(segment.token_id, segment.start, segment.end) for segment in segments], [(1, 0, 2), (2, 3, 4), (1, 4, 6)])

    def test_all_blank_and_empty(self):
        self.assertEqual(evaluation.segments(np.zeros((3, 2)), blank_id=0), [])
        self.assertEqual(evaluation.segments(np.zeros((0, 2)), blank_id=0), [])

    def test_output_first_frame_and_margin(self):
        vocab = {0: "[PAD]", 1: "a", 2: STRESSED_A, 3: "ɐ"}
        log_probs = np.full((6, 4), -9.0)
        rows = [  # (кадр): a, á, ɐ
            (0, -0.2, -1.0, -9.0),  # сегмент «a»: на втором кадре запас ударения −0,1
            (1, -0.5, -0.6, -9.0),
            (2, -9.0, -9.0, -9.0),  # blank (все прочие)
            (3, -2.0, -0.1, -9.0),  # сегмент «á»: запасы 1,9 и 1,7
            (4, -2.0, -0.3, -9.0),
            (5, -9.0, -9.0, -0.05),  # редуцированная — двойника нет
        ]
        log_probs[2, 0] = 0.0
        for frame, a, stressed, reduced in rows:
            log_probs[frame, 1:] = (a, stressed, reduced)
        output = evaluation.output_from_log_probs(log_probs, 0, vocab)
        self.assertEqual(output.tokens, ["a", STRESSED_A, "ɐ"])
        self.assertEqual(output.first_lp, [-0.2, -0.1, -0.05])
        self.assertAlmostEqual(output.margins[0], -0.1, places=5)  # max(−0,8; −0,1) по кадрам сегмента «a»
        self.assertAlmostEqual(output.margins[1], 1.9, places=5)  # max(1,9; 1,7) по кадрам сегмента «á»
        self.assertIsNone(output.margins[2])

    def test_output_acute_margin(self):
        # Те же кадры: p(ударных) на кадре — exp(log-prob «á»); log-шансы берутся максимумом по сегменту.
        vocab = {0: "[PAD]", 1: "a", 2: STRESSED_A, 3: "ɐ"}
        log_probs = np.full((6, 4), -9.0)
        for frame, a, marked, reduced in [(0, -0.2, -1.0, -9.0), (1, -0.5, -0.6, -9.0), (3, -2.0, -0.1, -9.0), (4, -2.0, -0.3, -9.0), (5, -9.0, -9.0, -0.05)]:
            log_probs[frame, 1:] = (a, marked, reduced)
        output = evaluation.output_from_log_probs(log_probs, 0, vocab)
        self.assertAlmostEqual(output.acute[0], -0.6 - math.log1p(-math.exp(-0.6)), places=5)  # кадр 1 сильнее кадра 0
        self.assertAlmostEqual(output.acute[1], -0.1 - math.log1p(-math.exp(-0.1)), places=5)
        self.assertAlmostEqual(output.acute[2], -9.0 - math.log1p(-math.exp(-9.0)), places=5)  # редуцированная: ударный токен почти невозможен
        self.assertIsNone(evaluation.output_from_log_probs(log_probs[:, [0, 1, 1, 3]], 0, {0: "[PAD]", 1: "a", 3: "ɐ"}).acute)  # словарь без ударных токенов

    def test_twin_maps(self):
        stressed, plain = evaluation.twin_maps({0: "[PAD]", 1: "a", 2: STRESSED_A, 3: "ɐ"})
        self.assertEqual(stressed, {1: 2})
        self.assertEqual(plain, {2: 1})
        self.assertEqual(evaluation.twin_maps({0: "[PAD]", 1: "a"}), ({}, {}))


class WordsTest(unittest.TestCase):
    def test_aligned_word(self):
        [result] = words("д+ома", ["d", "o", "m", "a"])
        self.assertEqual((result.word, result.gold, result.status, result.source), ("дома", 0, "ok", "corpus"))
        self.assertEqual(result.vowel_tokens, ["o", "a"])
        self.assertEqual(result.n_vowels, 2)
        self.assertEqual(result.stressed, [False, False])

    def test_two_words_with_boundary(self):
        results = words("с+обаку д+ома", ["s", "o", "b", "ɐ", "k", "u", "|", "d", "o", "m", "a"])
        self.assertEqual([(result.word, result.gold, result.status) for result in results], [("собаку", 0, "ok"), ("дома", 0, "ok")])
        self.assertEqual(results[0].vowel_tokens, ["o", "ɐ", "u"])

    def test_monosyllables_are_not_scored(self):
        # «сто́м» — односложное; многосложному оно мешать не должно.
        results = words("д+ома ст+ом на", ["d", "o", "m", "a", "|", "s", "t", "o", "m", "|", "n", "ɐ"])
        self.assertEqual([(result.word, result.status, result.vowel_tokens) for result in results], [("дома", "ok", ["o", "a"])])

    def test_dropped_vowel_is_unaligned(self):
        [result] = words("ч+увством", ["tɕ", "u", "s", "t", "v", "m"])
        self.assertEqual(result.status, "unaligned")
        self.assertEqual(result.vowel_tokens, ["u"])

    def test_ambiguous_reduced_run(self):
        # Ударная «а» среди таких же редукций без якорей: какое из «ə ɐ» — её, по гласным не понять.
        results = words("на с+ама д+ома", ["n", "ɐ", "ə", "ɐ", "d", "o", "m", "a"])
        self.assertEqual((results[0].word, results[0].status, results[0].vowel_tokens), ("сама", "ambiguous", ["ə", "ɐ"]))
        self.assertEqual(results[1].status, "ok")

    def test_consonant_anchors_remove_ambiguity(self):
        # Тот же «ɐ ə», но вокруг — согласные на своих местах: пара однозначна.
        results = words("с+ама д+ома", ["ɐ", "ə", "d", "o", "m", "a"])
        self.assertEqual([(result.word, result.status) for result in results], [("сама", "ok"), ("дома", "ok")])

    def test_unknown_token_excludes_word(self):
        [result] = words("д+ома", ["d", "o", "m", inventory.UNK])
        self.assertEqual(result.status, "unk")

    def test_homograph_and_dictionary_sources(self):
        [result] = words("з+амок", ["z", "a", "m", "o", "k"])
        self.assertTrue(result.homograph)
        [result] = words("мука", ["m", "u", "k", "a"])
        self.assertEqual((result.source, result.gold, result.homograph), ("dictionary", 0, False))
        [result] = words("м+ука", ["m", "u", "k", "a"])
        self.assertEqual(result.source, "corpus")

    def test_rejected_text_gives_no_words(self):
        # Неразрешённое многосложное слово или иностранный токен — реплика целиком вне оценки.
        self.assertEqual(words("д+ома thrillingly", ["d", "o"]), [])
        self.assertEqual(words("д+ома собака", ["d", "o"]), [])  # «собака» без метки и без словарной записи


class DecisionsTest(unittest.TestCase):
    def test_heuristic_rules(self):
        unique = score("дома", 0, ["ɐ", "a"])
        self.assertEqual(evaluation.decide(unique, "heuristic", strict=True), 1)
        self.assertEqual(evaluation.decide(unique, "heuristic", strict=False), 1)
        several = score("собаку", 0, ["o", "ɐ", "u"], first_lp=[-0.3, -0.2, -0.5])
        self.assertIsNone(evaluation.decide(several, "heuristic", strict=True))
        self.assertEqual(evaluation.decide(several, "heuristic", strict=False), 0)
        none = score("молока", 2, ["ɐ", "ə", "ɪ"])
        self.assertIsNone(evaluation.decide(none, "heuristic", strict=False))

    def test_stress_rules(self):
        unique = score("дома", 0, [STRESSED_O, "a"], margins=[1.5, -0.4])
        self.assertEqual(evaluation.decide(unique, "stress", strict=True), 0)
        self.assertEqual(evaluation.decide(unique, "stress", strict=False), 0)
        silent = score("собаку", 0, ["o", "ɐ", "u"], margins=[-0.5, None, -0.2])
        self.assertIsNone(evaluation.decide(silent, "stress", strict=True))
        self.assertEqual(evaluation.decide(silent, "stress", strict=False), 2)  # ближе всех к ударению — «u»
        reduced = score("молока", 2, ["ɐ", "ə", "ɪ"])
        self.assertIsNone(evaluation.decide(reduced, "stress", strict=False))
        two = score("замок", 0, [STRESSED_A, STRESSED_O], margins=[1.0, 2.0])
        self.assertIsNone(evaluation.decide(two, "stress", strict=True))
        self.assertEqual(evaluation.decide(two, "stress", strict=False), 1)

    def test_equal_margins_fall_back_to_full_vowel_probability(self):
        # В момент инициализации строки двойников равны: запасы у всех полных гласных одинаковы,
        # и правило принуждения совпадает с эвристикой базовой модели.
        tied = score("собаку", 0, ["o", "ɐ", "u"], margins=[-0.69, None, -0.69], first_lp=[-0.1, -0.5, -0.4])
        self.assertEqual(evaluation.decide(tied, "stress", strict=False), evaluation.decide(tied, "heuristic", strict=False))

    def test_float_noise_in_margins_is_a_tie(self):
        # На реальной модели копии строк дают логиты, расходящиеся на ~1e-6 (проверено на 150 репликах
        # RUSLAN): такой «запас» — не свидетельство ударения, и решает log-prob гласной, как у эвристики.
        noisy = score("собаку", 0, ["o", "ɐ", "u"], margins=[-2.3e-6, None, 4.7e-6], first_lp=[-0.7, -0.5, -1.4])
        self.assertEqual(evaluation.decide(noisy, "stress", strict=False), evaluation.decide(noisy, "heuristic", strict=False))
        # Настоящий запас сильнее log-prob: «u» слышна ударной вопреки меньшему first_lp.
        real = score("собаку", 0, ["o", "ɐ", "u"], margins=[-0.01, None, 0.01], first_lp=[-0.7, -0.5, -1.4])
        self.assertEqual(evaluation.decide(real, "stress", strict=False), 2)

    def test_missing_vowel_keeps_word_positions(self):
        # У «забо́та» первая гласная не выровнена: в усечённом списке ударная «о» первая,
        # в слове — вторая. Решение называет позицию в слове, а не в усечённом списке.
        dropped = score("забота", 1, ["o", "ɐ"], stressed=["o"], margins=[2.0, None], status="unaligned", aligned=(1, 2))
        self.assertEqual((evaluation.decide(dropped, "stress", strict=True), evaluation.decide(dropped, "stress", strict=False)), (1, 1))
        self.assertEqual((evaluation.decide(dropped, "heuristic", strict=True), evaluation.decide(dropped, "heuristic", strict=False)), (1, 1))

    def test_alignment_reports_positions_of_kept_vowels(self):
        # Модель не выдала первую гласную «забота»: остальные — однозначно вторая и третья,
        # статус «unaligned» остаётся в отчёте.
        [result] = words("заб+ота", ["z", "b", STRESSED_O, "t", "ə"], margins=[None, None, 2.0, None, None])
        self.assertEqual((result.status, result.vowel_tokens, result.aligned), ("unaligned", ["o", "ə"], (1, 2)))
        self.assertEqual((evaluation.decide(result, "stress", strict=True), evaluation.decide(result, "stress", strict=False)), (1, 1))
        self.assertEqual((evaluation.decide(result, "heuristic", strict=True), evaluation.decide(result, "heuristic", strict=False)), (1, 1))

    def test_indistinguishable_remainder_is_not_decided(self):
        # Две одинаковые буквы выданы одной гласной: какой из них она отвечает — неизвестно,
        # номер в усечённом списке выдал бы за ответ первую гласную слова.
        collapsed = score("шее", 0, ["e"], stressed=["e"], margins=[2.0], status="unaligned")
        self.assertIsNone(evaluation.decide(collapsed, "stress", strict=False))
        self.assertIsNone(evaluation.decide(collapsed, "heuristic", strict=False))


class RatesTest(unittest.TestCase):
    def test_wilson_interval_matches_policy_upper_bound(self):
        low, high = evaluation.wilson_interval(240, 400)
        self.assertAlmostEqual(high, policy.wilson_upper_bound(240, 400))  # верхняя граница точности
        self.assertAlmostEqual(low, 1.0 - policy.wilson_upper_bound(160, 400))  # нижняя = 1 − верхняя граница ошибок
        self.assertEqual(evaluation.wilson_interval(0, 0), (None, None))
        self.assertEqual(evaluation.wilson_interval(3, 3)[1], 1.0)
        self.assertAlmostEqual(evaluation.wilson_interval(3, 3)[0], 1.0 - policy.wilson_upper_bound(0, 3))
        self.assertEqual(evaluation.wilson_interval(0, 3)[0], 0.0)

    def test_rate(self):
        result = evaluation.rate(2, 4)
        self.assertEqual((result["correct"], result["decisions"], result["accuracy"]), (2, 4, 0.5))
        self.assertEqual(evaluation.rate(0, 0)["accuracy"], None)

    def test_family_metrics(self):
        scores = [
            score("дома", 1, ["ɐ", "a"]),  # единственная полная — «a»: строгое решение верное
            score("собаку", 0, ["o", "ɐ", "u"], first_lp=[-0.3, -0.2, -0.5]),
            score("мука", 1, ["o", "ɐ", "u"], first_lp=[-0.5, -0.2, -0.1]),  # редукция не кандидат: выбор «u» неверен
            score("замок", 0, ["ɐ", "ə"]),  # без полных гласных решений нет
        ]
        result = evaluation.family_metrics(scores, "heuristic")
        self.assertEqual(result["words"], 4)
        self.assertEqual((result["strict"]["decisions"], result["strict"]["correct"], result["strict"]["coverage"]), (1, 1, 0.25))
        self.assertEqual((result["forced"]["decisions"], result["forced"]["correct"]), (3, 2))
        self.assertEqual(evaluation.family_metrics(scores, "stress")["forced"]["decisions"], 0)


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.base = [
            score("дома", 1, ["ɐ", "a"], utterance="a"),
            score("мука", 1, ["ɐ", "a"], utterance="b"),
            score("собаку", 0, ["o", "ɐ", "u"], first_lp=[-0.3, -0.2, -0.5], utterance="c"),
            score("замок", 0, ["a", "o"], first_lp=[-0.2, -0.4], utterance="d", homograph=True),
        ]
        self.other = [
            score("дома", 1, ["ɐ", STRESSED_A], margins=[-1.0, 2.0], utterance="a"),
            score("мука", 1, ["ɐ", "a"], status="unaligned", utterance="b"),
            score("собаку", 0, ["o", "ɐ", "u"], margins=[-0.5, None, -0.2], utterance="c"),
            score("замок", 0, [STRESSED_A, "a"], margins=[1.0, -3.0], utterance="d", homograph=True),
        ]

    def test_common_words_and_paired_counts(self):
        result = evaluation.compare(self.base, self.other, min_words=1)
        self.assertEqual((result["words"], result["common"]), (4, 3))
        self.assertEqual(result["excluded"], {"base": {}, "other": {"unaligned": 1}})
        base, other = result["base_heuristic"], result["other_stress"]
        self.assertEqual((base["strict"]["decisions"], base["strict"]["correct"]), (1, 1))
        self.assertEqual((base["forced"]["decisions"], base["forced"]["correct"]), (3, 3))
        self.assertEqual((other["strict"]["decisions"], other["strict"]["correct"]), (2, 2))
        self.assertEqual(other["strict"]["coverage"], round(2 / 3, 4))
        self.assertEqual((other["forced"]["decisions"], other["forced"]["correct"]), (3, 2))
        paired = result["paired"]
        self.assertEqual(paired["strict"]["words"], 1)
        self.assertEqual(paired["strict"]["both_correct"], 1)
        self.assertEqual(paired["forced"]["words"], 3)
        self.assertEqual(
            {key: paired["forced"][key] for key in ("both_correct", "base_only_correct", "other_only_correct", "both_wrong")},
            {"both_correct": 2, "base_only_correct": 1, "other_only_correct": 0, "both_wrong": 0},
        )
        self.assertEqual(paired["forced"]["other"]["accuracy"], round(2 / 3, 4))
        self.assertEqual(result["gate"]["verdict"], "FAIL")
        self.assertFalse(result["gate"]["non_overlapping"])

    def test_breakdowns(self):
        result = evaluation.compare(self.base, self.other, seen={"дома", "собаку"}, min_words=1)
        self.assertEqual({name: part["words"] for name, part in result["by_seen"].items()}, {"seen": 2, "unseen": 1})
        self.assertEqual({name: part["words"] for name, part in result["by_n_vowels"].items()}, {"2": 2, "3": 1})
        self.assertEqual({name: part["words"] for name, part in result["by_homograph"].items()}, {"homograph": 1, "plain": 2})
        self.assertEqual(result["by_seen"]["unseen"]["forced"]["other"]["correct"], 1)
        # Ошибка принудительного решения дообученной модели — с выходом обеих моделей, для разбора.
        self.assertEqual(
            result["errors"],
            [{"utterance": "c", "word": "собаку", "gold": 0, "base": 0, "other": 2, "base_vowels": ["o", "ɐ", "u"], "other_vowels": ["o", "ɐ", "u"]}],
        )

    def test_gate_pass_needs_non_overlapping_intervals(self):
        # Gold один на слово в обеих списках: ударение на «0» в первых 240 словах из 400, дальше на «1».
        golds = [0 if index < 240 else 1 for index in range(400)]
        # База: две полные гласные, принудительное решение всегда «0» — верно в 240 случаях (60 %).
        base = [score("слово", gold, ["o", "a"], first_lp=[-0.1, -0.5], utterance=str(index)) for index, gold in enumerate(golds)]

        def trained(wrong: int) -> list:
            # Дообученная: верное решение везде, кроме последних ``wrong`` слов (запас ударения на другой гласной).
            scores = []
            for index, gold in enumerate(golds):
                choice = gold if index < 400 - wrong else 1 - gold
                margins = [1.0, -1.0] if choice == 0 else [-1.0, 1.0]
                scores.append(score("слово", gold, [STRESSED_O, "a"], margins=margins, utterance=str(index)))
            return scores

        passed = evaluation.compare(base, trained(40))  # 90 % против 60 %: интервалы расходятся
        self.assertEqual(passed["gate"]["verdict"], "PASS")
        self.assertTrue(passed["gate"]["non_overlapping"])
        self.assertAlmostEqual(passed["gate"]["improvement"], 0.3)
        self.assertEqual(evaluation.compare(base, trained(150))["gate"]["verdict"], "FAIL")  # 62,5 % против 60 %: в пределах шума
        self.assertEqual(evaluation.compare(base, trained(250))["gate"]["verdict"], "FAIL")  # хуже базы

    def test_two_stress_systems_compare_by_stressed_tokens(self):
        # Этап 4 против этапа 3: обе модели решают ударными токенами, а не эвристикой «полная гласная».
        # «до́ма»: единственная полная гласная — вторая, но запас ударения больше у первой.
        first = [score("дома", 0, ["ɐ", "a"], margins=[-1.0, -2.0], utterance="a")]
        second = [score("дома", 0, ["ɐ", "a"], margins=[-1.0, -2.0], utterance="a")]
        default = evaluation.compare(first, second, min_words=1)
        self.assertEqual((default["paired"]["forced"]["base"]["correct"], default["paired"]["forced"]["other"]["correct"]), (0, 1))
        both = evaluation.compare(first, second, min_words=1, base_family="stress")
        self.assertEqual((both["paired"]["forced"]["words"], both["paired"]["forced"]["base"]["correct"], both["paired"]["forced"]["other"]["correct"]), (1, 1, 1))
        self.assertEqual(both["paired"]["forced"]["base_only_correct"], 0)
        self.assertEqual(both["gate"]["verdict"], "FAIL")  # равные точности — интервалы совпадают
        self.assertEqual(both["by_seen"]["unseen"]["forced"]["words"], 1)  # разрезы считаются по тем же семействам

    def test_too_few_words_is_unknown(self):
        result = evaluation.compare(self.base[:1], self.other[:1])
        self.assertEqual(result["gate"]["verdict"], "UNKNOWN")

    def test_misaligned_lists_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluation.compare(self.base, self.other[::-1])

    def test_system_summary(self):
        result = evaluation.system_summary(self.other)
        self.assertEqual(result["words"], 4)
        self.assertEqual(result["status"], {"ok": 3, "unaligned": 1})
        self.assertEqual(result["stressed_vowels"], 2)
        self.assertEqual(result["stress"]["strict"]["decisions"], 2)


class PairsTest(unittest.TestCase):
    """Слова ровно с двумя гласными: непрерывная оценка «какая гласная ударная» для калибровки политики."""

    VOCAB = [inventory.PAD, "z", "m", "s", "t", "n", inventory.WORD_BOUNDARY, "a", "o", "ə", "ɐ", STRESSED_A, STRESSED_O]
    HEARD = ["s", "t", "a", "|", "z", "z", "a", "a", "a", "m", "m", "ə", "ə", "|"]  # «ста́ за́мок»
    OTHER = ["s", "t", "a", "|", "z", "z", "ɐ", "ɐ", "o", "o", "m", "m", "|"]  # «ста́ замо́к»

    def test_vowel_indices_follow_the_alignment(self):
        [result] = words("д+ома", ["d", "o", "m", "a"])
        self.assertEqual(result.vowel_indices, (1, 3))
        results = words("с+обаку д+ома", ["s", "o", "b", "ɐ", "k", "u", "|", "d", "o", "m", "a"])
        self.assertEqual([result.vowel_indices for result in results], [(1, 3, 5), (8, 10)])
        [dropped] = words("ч+увством", ["tɕ", "u", "s", "t", "v", "m"])
        self.assertEqual(dropped.vowel_indices, (1,))  # только выровненные гласные — как ``vowel_tokens``

    def test_forward_sample_prefers_the_heard_stress(self):
        # «замок»: правила дают [a ə] («за́мок») против [ɐ o] («замо́к»); остальная реплика в обеих гипотезах одна и та же.
        tokens = ["s", "t", "a", "|", "z", "a", "m", "ə", "|"]
        zamok = score("замок", 0, ["a", "ə"], homograph=True, indices=(5, 7))
        heard, ids = frame_log_probs(self.HEARD, self.VOCAB)
        blank = ids[inventory.PAD]
        self.assertGreater(evaluation.forward_sample(tokens, zamok, heard, ids, blank), 5.0)
        self.assertLess(evaluation.forward_sample(tokens, zamok, *frame_log_probs(self.OTHER, self.VOCAB), blank), -5.0)

    def test_forward_sample_keeps_context_and_marks_stress(self):
        # Дообученная модель: контекст остаётся как выдан (с ударными знаками), у целевого слова ударный токен на первой или второй гласной.
        tokens = [STRESSED_O, "n", "|", "z", "a", "m", "ə"]
        zamok = score("замок", 0, ["a", "ə"], indices=(4, 6))
        heard, ids = frame_log_probs([STRESSED_O, "n", "|", "z", "z", STRESSED_A, "m", "m", "ə", "ə"], self.VOCAB)
        blank = ids[inventory.PAD]
        expected = alignment.ctc_forward_score(heard, [ids[token] for token in [STRESSED_O, "n", "|", "z", STRESSED_A, "m", "ə"]], blank)
        expected -= alignment.ctc_forward_score(heard, [ids[token] for token in [STRESSED_O, "n", "|", "z", "ɐ", "m", STRESSED_O]], blank)
        self.assertAlmostEqual(evaluation.forward_sample(tokens, zamok, heard, ids, blank, stressed=True), expected, places=9)
        with self.assertRaises(ValueError):
            evaluation.forward_sample(tokens, score("собаку", 0, ["o", "ɐ", "u"], indices=(4, 5, 6)), heard, ids, blank)  # три гласные — не пара

    def test_acute_sample(self):
        # Определена и тогда, когда одна из гласных редуцированная (у той нет двойника — разность запасов была бы не определена).
        first = score("дома", 0, [STRESSED_O, "ɐ"], acute=(1.5, -0.4))
        self.assertAlmostEqual(evaluation.acute_sample(first), 1.9)
        second = score("дома", 1, ["ɐ", STRESSED_A], acute=(-0.2, 0.7))
        self.assertAlmostEqual(evaluation.acute_sample(second), -0.9)
        self.assertIsNone(evaluation.acute_sample(score("собаку", 0, ["o", "ɐ", "u"], acute=(0.1, 0.2, 0.3))))  # три гласные — вне парной оценки
        self.assertIsNone(evaluation.acute_sample(score("дома", 0, ["ɐ", "a"], status="unaligned", acute=(0.1, 0.2))))  # слово не выровнено
        self.assertIsNone(evaluation.acute_sample(score("дома", 0, ["ɐ", "a"])))  # словарь без ударных токенов — оценки нет

    def test_acute_sample_from_model_output(self):
        vocab = [inventory.PAD, "d", "m", "ɐ", "a", "o", STRESSED_A, STRESSED_O]  # у каждого ударного токена есть безударный двойник
        log_probs, ids = frame_log_probs([STRESSED_O, STRESSED_O, "d", "m", "ɐ", "ɐ"], vocab)  # лишние кадры того же токена — тот же сегмент
        output = evaluation.output_from_log_probs(log_probs, 0, dict(enumerate(vocab)))
        [result] = evaluation.utterance_words(output, resolve_stress(parse_text("д+ома"), DICTIONARY), costs(), DICTIONARY)
        self.assertEqual((result.vowel_indices, len(result.acute)), ((0, 3), 2))
        self.assertGreater(evaluation.acute_sample(result), 5.0)  # ударный токен на первой гласной слова
        log_probs, _ = frame_log_probs(["d", "ɐ", "ɐ", "m", STRESSED_A], vocab)
        output = evaluation.output_from_log_probs(log_probs, 0, dict(enumerate(vocab)))
        [result] = evaluation.utterance_words(output, resolve_stress(parse_text("д+ома"), DICTIONARY), costs(), DICTIONARY)
        self.assertLess(evaluation.acute_sample(result), -5.0)

    def test_pair_metrics(self):
        result = evaluation.pair_metrics([(2.0, 0), (-3.0, 1), (1.0, 1), (-0.5, 0), (0.0, 0)])
        self.assertEqual(result["words"], 5)
        self.assertEqual(result["auc"], round(4 / 6, 4))  # первая гласная (gold 0): 2,0 выигрывает обе, −0,5 и 0,0 — только у −3,0
        self.assertEqual((result["at_zero"]["decisions"], result["at_zero"]["correct"]), (4, 2))  # нулевой запас — не решение
        self.assertEqual(result["at_zero"]["accuracy"], 0.5)
        self.assertEqual(evaluation.pair_metrics([(1.0, 0), (1.0, 1)])["auc"], 0.5)  # равные оценки — монета
        self.assertIsNone(evaluation.pair_metrics([(1.0, 0), (2.0, 0)])["auc"])  # один класс — AUC не определён
        empty = evaluation.pair_metrics([])
        self.assertEqual((empty["words"], empty["auc"], empty["at_zero"]["decisions"], empty["at_zero"]["accuracy"]), (0, None, 0, None))

    def test_policy_report(self):
        calibration = [(2.0 + index / 100, 0) for index in range(36)] + [(-2.5, 1), (1.55, 1), (-1.65, 0), (0.1, 1)]
        validation = {"ruslan:test": [(3.0, 0)] * 30 + [(-3.0, 1)] * 10 + [(1.0, 1), (0.2, 0)], "ruslan:dev": [(3.0, 0)]}
        report = evaluation.policy_report(calibration, validation, risk_limit=0.1, source="ruslan:calibration")
        self.assertEqual((report["risk_limit"], report["threshold"], report["calibrated"]), (0.1, 1.65, True))
        self.assertEqual((report["calibration"]["split"], report["calibration"]["decisions"], report["calibration"]["errors"]), ("ruslan:calibration", 37, 0))
        proven = report["validation"]["ruslan:test"]
        self.assertEqual((proven["words"], proven["decisions"], proven["errors"], proven["coverage"]), (42, 40, 0, 40 / 42))
        self.assertTrue(proven["proven"])
        self.assertFalse(report["validation"]["ruslan:dev"]["proven"])  # одно верное решение риск не доказывает
        json.dumps(report)  # бесконечный порог в JSON не попадает

    def test_policy_report_without_proof(self):
        report = evaluation.policy_report([(0.5, 0), (0.6, 1)], {"ruslan:test": [(3.0, 0)] * 50}, risk_limit=0.1, source="ruslan:calibration")
        self.assertEqual((report["threshold"], report["calibrated"]), (None, False))
        self.assertEqual(report["validation"]["ruslan:test"], {"words": 50, "decisions": 0, "errors": 0, "coverage": 0.0, "risk": None, "risk_wilson_high": None, "proven": None})

    def test_rule_report(self):
        # Строгое правило без порога: 40 верных решений на калибровке доказывают риск ≤ 10 %, 3 слова без ударного токена — отказы.
        calibration = [score("дома", 0, [STRESSED_O, "ɐ"])] * 40 + [score("дома", 0, ["ɐ", "a"])] * 3
        validation = {"ruslan:test": [score("дома", 0, [STRESSED_O, "ɐ"])] * 30 + [score("дома", 1, [STRESSED_O, "ɐ"])] * 2 + [score("дома", 0, ["ɐ", "a"])] * 5, "ruslan:dev": [score("дома", 0, [STRESSED_O, "ɐ"])]}
        report = evaluation.rule_report(calibration, validation, "stress", risk_limit=0.1, source="ruslan:calibration")
        self.assertEqual((report["family"], report["calibrated"]), ("stress", True))
        self.assertEqual((report["calibration"]["split"], report["calibration"]["words"], report["calibration"]["decisions"], report["calibration"]["errors"]), ("ruslan:calibration", 43, 40, 0))
        self.assertAlmostEqual(report["calibration"]["coverage"], 40 / 43, places=9)
        self.assertLessEqual(report["calibration"]["risk_wilson_high"], 0.1)
        proven = report["validation"]["ruslan:test"]
        self.assertEqual((proven["words"], proven["decisions"], proven["errors"]), (37, 32, 2))
        self.assertFalse(proven["proven"])  # 2 ошибки из 32 — риск не доказан
        self.assertFalse(report["validation"]["ruslan:dev"]["proven"])  # одно верное решение риск не доказывает
        json.dumps(report)

    def test_rule_report_without_proof(self):
        calibration = [score("дома", 0, [STRESSED_O, "ɐ"])] * 39 + [score("дома", 1, [STRESSED_O, "ɐ"])]  # 1 ошибка из 40: верхняя граница выше предела
        report = evaluation.rule_report(calibration, {"ruslan:test": [score("дома", 0, [STRESSED_O, "ɐ"])] * 50}, "stress", risk_limit=0.1, source="ruslan:calibration")
        self.assertFalse(report["calibrated"])
        self.assertEqual((report["calibration"]["decisions"], report["calibration"]["errors"]), (40, 1))
        self.assertEqual(report["validation"]["ruslan:test"], {"words": 50, "decisions": 0, "errors": 0, "coverage": 0.0, "risk": None, "risk_wilson_high": None, "proven": None})

    def test_rule_report_heuristic_and_unaligned(self):
        # Эвристика: строгое решение — единственная полная гласная; невыровненные слова — отказы.
        calibration = [score("дома", 0, ["o", "ɐ"])] * 40
        validation = {"ruslan:test": [score("дома", 0, ["ɐ", "a"]), score("дома", 0, ["o", "ɐ"], status="unaligned")]}
        report = evaluation.rule_report(calibration, validation, "heuristic", risk_limit=0.1, source="ruslan:calibration")
        self.assertTrue(report["calibrated"])
        self.assertEqual((report["validation"]["ruslan:test"]["words"], report["validation"]["ruslan:test"]["decisions"]), (2, 1))
        with self.assertRaises(ValueError):
            evaluation.rule_report([], {}, "letter", risk_limit=0.1, source="ruslan:calibration")


class LettersTest(unittest.TestCase):
    def test_levenshtein_align(self):
        distance, pairs = evaluation.levenshtein_align(list("коп"), list("ок"))
        self.assertEqual(distance, 2)
        self.assertEqual(pairs, [(0, None), (1, 0), (2, 1)])
        self.assertEqual(evaluation.levenshtein_align([], ["а"]), (1, [(None, 0)]))
        self.assertEqual(evaluation.levenshtein_align(["а"], []), (1, [(0, None)]))
        self.assertEqual(evaluation.levenshtein_align(["а", "б"], ["а", "б"]), (0, [(0, 0), (1, 1)]))

    def test_letter_counts(self):
        reference = ["м", "о" + ACUTE, "й", "|", "д", "о" + ACUTE, "м", "а"]
        hypothesis = ["м", "а" + ACUTE, "й", "|", "д", "о", "м", "а"]
        counts = evaluation.letter_counts(reference, hypothesis)
        self.assertEqual(counts["symbols"], 8)
        self.assertEqual(counts["errors_stress"], 2)  # о́ → а́ и о́ → о
        self.assertEqual(counts["errors_plain"], 1)  # о → а
        self.assertEqual((counts["stressed_checked"], counts["stressed_correct"]), (1, 0))  # только «о́» в «дома»: «мой» односложное
        self.assertEqual((counts["stressed_predicted"], counts["stressed_false"]), (1, 1))
        self.assertEqual((counts["words"], counts["word_errors"]), (2, 1))

    def test_letter_metrics(self):
        counts = evaluation.letter_counts(["д", "о" + ACUTE, "м", "а"], ["д", "о" + ACUTE, "м", "а"])
        empty = evaluation.letter_counts([], [])
        result = evaluation.letter_metrics([counts, empty])
        self.assertEqual((result["cer"], result["cer_stress"], result["wer"]), (0.0, 0.0, 0.0))
        self.assertEqual((result["stress_recall"], result["stress_precision"]), (1.0, 1.0))


class DriftTest(unittest.TestCase):
    def test_drift_counts(self):
        base = ["d", "o", "m", "a", "|", "ɐ"]
        other = ["d", STRESSED_O, "m", "ə", "|", "ɐ", "s"]
        counts = evaluation.drift_counts(base, other)
        self.assertEqual((counts["distance"], counts["base_tokens"], counts["insertions"], counts["deletions"]), (2, 6, 1, 0))
        self.assertEqual(counts["sub_vowel_full"], 1)
        self.assertEqual(counts["sub_consonant"], 0)
        self.assertEqual(counts["base_vowel_full"], 2)
        self.assertEqual(counts["base_vowel_reduced"], 1)

    def test_stress_marks_are_not_drift(self):
        counts = evaluation.drift_counts(["d", "o", "m", "a"], ["d", STRESSED_O, "m", STRESSED_A])
        self.assertEqual(counts["distance"], 0)
        counts = evaluation.drift_counts(["d", STRESSED_O, "m", STRESSED_A], ["d", "o", "m", STRESSED_A])  # дообученная модель — эталон сравнения
        self.assertEqual(counts["distance"], 0)
        counts = evaluation.drift_counts(["d", STRESSED_O, "m", STRESSED_A], ["d", "o", "m", "ə"])
        self.assertEqual((counts["distance"], counts["sub_vowel_full"], counts["base_vowel_full"]), (1, 1, 2))  # ударная гласная — полная, не согласная
        self.assertEqual(evaluation.token_class("ɨ"), "vowel_full")
        self.assertEqual(evaluation.token_class("ʊ"), "vowel_reduced")
        self.assertEqual(evaluation.token_class("tɕ"), "consonant")
        self.assertEqual(evaluation.token_class("|"), "boundary")
        self.assertEqual(evaluation.token_class(inventory.UNK), "unk")

    def test_drift_metrics(self):
        counts = evaluation.drift_counts(["d", "o", "m", "a", "|", "ɐ"], ["d", STRESSED_O, "m", "ə", "|", "ɐ", "s"])
        result = evaluation.drift_metrics([counts])
        self.assertAlmostEqual(result["per"], 2 / 6, places=4)
        self.assertEqual(result["substitution_rate"]["vowel_full"], 0.5)
        self.assertEqual(result["substitution_rate"]["vowel_reduced"], 0.0)


if __name__ == "__main__":
    unittest.main()
