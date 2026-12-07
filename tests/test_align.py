"""Тесты выравнивания гласных текста на гласные вывода base."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import align  # noqa: E402
from stress_audio_qa.labels import TextVowel  # noqa: E402


def costs() -> align.CostModel:
    """Ручные таблицы: у каждой буквы свой «свой» токен и одна частая редукция."""
    stressed = {
        "а": {"a": 80, "ɐ": 10, "ə": 10},
        "о": {"o": 85, "ɐ": 8, "ə": 7},
        "у": {"u": 90, "ʊ": 10},
        "и": {"i": 90, "ɪ": 10},
    }
    unstressed = {
        "а": {"ə": 50, "ɐ": 40, "a": 10},
        "о": {"ə": 50, "ɐ": 40, "o": 10},
        "у": {"ʊ": 80, "u": 20},
        "и": {"ɪ": 80, "i": 20},
    }
    return align.CostModel(stressed, unstressed, delta=0.35)


def vowel(letter: str, stressed: bool, count: int = 3) -> TextVowel:
    return TextVowel(letter, stressed, count, "corpus")


class AlignTest(unittest.TestCase):
    def test_exact_match_is_unambiguous(self):
        result = align.align_vowels([vowel("а", True), vowel("а", False), vowel("и", False)], ["a", "ə", "ɪ"], costs())
        self.assertEqual(result.pairs, (0, 1, 2))
        # Безударная «а» на «ə» неотличима от «удалена + вставлен schwa» — для целей это неважно,
        # ударная же гласная обязана быть однозначной.
        self.assertNotIn(0, result.ambiguous)
        self.assertEqual(result.inserted, ())

    def test_deleted_unstressed_vowel_leaves_neighbours_aligned(self):
        # «чу́вством»: «о» почти не произносится, base его не выдал.
        result = align.align_vowels([vowel("у", True), vowel("о", False)], ["u"], costs())
        self.assertEqual(result.pairs, (0, None))
        self.assertEqual(result.ambiguous, frozenset())
        self.assertEqual(result.leading_deletions, 0)
        self.assertEqual(result.trailing_deletions, 1)

    def test_stressed_vowel_next_to_deletion_is_unambiguous(self):
        # «со́баку» → base «s̪ o b ɐ k u»: ударная «о» — явная полная гласная.
        result = align.align_vowels([vowel("о", True), vowel("а", False), vowel("у", False)], ["o", "ɐ", "u"], costs())
        self.assertEqual(result.pairs, (0, 1, 2))
        self.assertNotIn(0, result.ambiguous)

    def test_ambiguous_reduced_run_is_flagged(self):
        # Ударная «а» среди таких же редукций: какое из «ɐ ə» — её, по гласным не понять.
        result = align.align_vowels([vowel("а", True), vowel("а", False)], ["ɐ", "ə"], costs())
        self.assertIn(0, result.ambiguous)
        self.assertIn(1, result.ambiguous)

    def test_inserted_base_vowel_is_reported(self):
        result = align.align_vowels([vowel("о", True)], ["ə", "o"], costs())
        self.assertEqual(result.pairs, (1,))
        self.assertEqual(result.inserted, (0,))
        self.assertEqual(result.ambiguous, frozenset())

    def test_leading_and_trailing_deletions(self):
        result = align.align_vowels([vowel("о", False), vowel("а", False), vowel("о", True), vowel("и", False)], ["o"], costs())
        self.assertEqual(result.pairs, (None, None, 0, None))
        self.assertEqual(result.leading_deletions, 2)
        self.assertEqual(result.trailing_deletions, 1)

    def test_stressed_vowel_wins_the_only_base_vowel(self):
        # Из трёх гласных base выдал одну «ə»: она достаётся ударной, две безударные считаются удалёнными.
        result = align.align_vowels([vowel("а", True), vowel("а", False), vowel("о", False)], ["ə"], costs())
        self.assertEqual(result.pairs, (0, None, None))
        self.assertEqual(result.ambiguous, frozenset())

    def test_aligned_vowel_that_may_be_deleted_is_flagged(self):
        # Ударная «а» на «ɐ», а «ə» рядом можно прочесть и как её редукцию, и как лишнюю.
        result = align.align_vowels([vowel("а", True)], ["ɐ", "ə"], costs())
        self.assertIn(0, result.ambiguous)

    def test_empty_inputs(self):
        result = align.align_vowels([], [], costs())
        self.assertEqual(result.pairs, ())
        result = align.align_vowels([vowel("а", True)], [], costs())
        self.assertEqual(result.pairs, (None,))
        self.assertEqual(result.leading_deletions, 1)

    def test_match_cost_follows_tables_and_smoothing(self):
        model = costs()
        self.assertLess(model.match_cost(vowel("а", True), "a"), model.match_cost(vowel("а", True), "ə"))
        self.assertLess(model.match_cost(vowel("а", False), "ə"), model.match_cost(vowel("а", False), "a"))
        # Незнакомая буква и пара из единичных наблюдений — явное несовпадение, а не «почти ноль»:
        # иначе невозможная пара стоила бы дешевле удаления ударной гласной.
        self.assertEqual(model.match_cost(vowel("э", True), "a"), align.MISMATCH)
        self.assertEqual(model.match_cost(vowel("э", True), "ə"), align.MISMATCH)
        self.assertEqual(model.match_cost(vowel("а", False), "ɨ"), align.MISMATCH)
        self.assertLess(model.match_cost(vowel("а", True), "ə"), align.MISMATCH)
        self.assertEqual(model.deletion_cost(vowel("о", False)), 0.35)
        self.assertEqual(model.deletion_cost(vowel("о", True)), 1.2)
        self.assertEqual(model.deletion_cost(vowel("ы", False)), 0.6)
        self.assertEqual(model.deletion_cost(vowel("а", True, 1)), 1.2)


    def test_family_and_agreement(self):
        self.assertEqual(align.family("bʲː"), "b")
        self.assertEqual(align.family("t̪s̪ː"), "ts")
        self.assertEqual(align.family("ɕː"), "ɕ")
        self.assertTrue(align.agrees(frozenset("б"), "bʲ"))  # палатализованный — тот же согласный
        self.assertFalse(align.agrees(frozenset("б"), "v"))
        self.assertTrue(align.agrees(frozenset("тц"), "t̪s̪"))
        self.assertTrue(align.agrees(frozenset("тц"), "t̪"))
        self.assertFalse(align.agrees(frozenset("т"), "t̪s̪"))
        # Столкновение гласных с «й» или без; ничего не ожидается — «j» уже не в счёт.
        self.assertTrue(align.agrees(frozenset({align.NOTHING, "й"}), None))
        self.assertTrue(align.agrees(frozenset({align.NOTHING, "й"}), "j"))
        self.assertTrue(align.agrees(frozenset({align.NOTHING}), None))
        self.assertFalse(align.agrees(frozenset({align.NOTHING}), "j"))
        self.assertFalse(align.agrees(frozenset("б"), None))

    def test_consonant_anchor_corrects_the_best_path(self):
        # «-ды́ был же́-»: base «d̪ ɨ b ɨ ɫ ʐ ɨ n̪» — три «ɨ» подряд. Пара «е → ɨ» неизвестна,
        # и по гласным дешевле сдвинуть ударную «был» на второй ɨ, а «е» удалить.
        vowels = [vowel("ы", False), vowel("ы", True, 1), vowel("е", False)]
        model = align.CostModel({"ы": {"ɨ": 90, "ɪ": 10}}, {"ы": {"ɨ": 80, "ɪ": 20}, "е": {"ɪ": 70, "ə": 30}})
        contexts = [(frozenset("д"), frozenset("б")), (frozenset("б"), frozenset("л")), (frozenset("ж"), frozenset("н"))]
        neighbors = [("d̪", "b"), ("b", "ɫ"), ("ʐ", "n̪")]
        bare = align.align_vowels(vowels, ["ɨ", "ɨ", "ɨ"], model)
        self.assertEqual(bare.pairs[1], 2)  # «был» уехал на гласную «же» (у какого ɨ первый «ы» — безразлично)
        self.assertIsNone(bare.pairs[2])
        anchored = align.align_vowels(vowels, ["ɨ", "ɨ", "ɨ"], model, contexts, neighbors)
        self.assertEqual(anchored.pairs[0:2], (0, 1))  # ударная «был» — на своём «ɨ» между b и ɫ
        self.assertIsNone(anchored.pairs[2])  # «е → ɨ» остаётся невозможной парой, третий ɨ — лишний
        self.assertEqual(anchored.inserted, (2,))

    def test_impossible_pair_needs_both_consonants(self):
        # «лес»: base выдал «a» — пары «е → a» нет в таблицах. Одной совпавшей согласной мало
        # (сдвиг на соседнюю гласную так же вероятен), обе совпали — позиция ударной известна.
        context = (frozenset("л"), frozenset("с"))
        one = align.align_vowels([vowel("е", True)], ["a"], costs(), [context], [("ɫ", "z̪")])
        self.assertEqual(one.pairs, (0,))
        self.assertIn(0, one.ambiguous)
        both = align.align_vowels([vowel("е", True)], ["a"], costs(), [context], [("ɫ", "s̪")])
        self.assertEqual(both.pairs, (0,))
        self.assertEqual(both.ambiguous, frozenset())

    def test_anchor_cost_follows_the_number_of_agreements(self):
        model = costs()
        context = (frozenset("л"), frozenset("с"))
        self.assertEqual(model.agreements(context, ("ɫ", "s̪")), 2)
        self.assertEqual(model.agreements(context, ("z̪", "s̪")), 1)
        self.assertEqual(model.agreements(context, ("z̪", "ʐ")), 0)
        base = model.match_cost(vowel("е", True), "e")
        self.assertAlmostEqual(model.anchored_cost(vowel("е", True), "e", context, ("ɫ", "s̪")), base - 0.55)
        self.assertAlmostEqual(model.anchored_cost(vowel("е", True), "e", context, ("z̪", "s̪")), base - 0.05)
        self.assertAlmostEqual(model.anchored_cost(vowel("е", True), "e", context, ("z̪", "ʐ")), base + 0.35)
        # Без контекста цена — только по гласным.
        self.assertAlmostEqual(model.anchored_cost(vowel("е", True), "e", context, (None, None)), base + 0.35)

    def test_consonant_anchor_removes_spurious_ambiguity(self):
        # Та же фраза, но пара «е → ɨ» известна: путь верен и без якорей, однако
        # альтернатива «ударную на второй ɨ, первый вставить, „е“ удалить» почти так же дешева.
        vowels = [vowel("ы", False), vowel("ы", True, 1), vowel("е", False)]
        model = align.CostModel({"ы": {"ɨ": 90, "ɪ": 10}}, {"ы": {"ɨ": 80, "ɪ": 20}, "е": {"ɪ": 70, "ə": 20, "ɨ": 10}})
        contexts = [(frozenset("д"), frozenset("б")), (frozenset("б"), frozenset("л")), (frozenset("ж"), frozenset("н"))]
        neighbors = [("d̪", "b"), ("b", "ɫ"), ("ʐ", "n̪")]
        bare = align.align_vowels(vowels, ["ɨ", "ɨ", "ɨ"], model)
        self.assertEqual(bare.pairs, (0, 1, 2))
        self.assertIn(1, bare.ambiguous)
        anchored = align.align_vowels(vowels, ["ɨ", "ɨ", "ɨ"], model, contexts, neighbors)
        self.assertEqual(anchored.pairs, (0, 1, 2))
        self.assertEqual(anchored.ambiguous, frozenset())
        self.assertLess(anchored.cost, bare.cost)


if __name__ == "__main__":
    unittest.main()
