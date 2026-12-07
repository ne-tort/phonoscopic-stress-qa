"""Тесты целей обучения: телефоны (псевдоразметка base + ударные токены) и буквы (истинный текст)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import align, inventory, labels  # noqa: E402
from stress_audio_qa.text_stress import parse_text, resolve_stress  # noqa: E402

BASE_TOKENS = "a b ɐ ə ɪ i s̪ | [UNK] [PAD] o u e ɛ æ ɨ ɵ ʉ k ɫ d̪ j m t̪ ʂ n̪ ʊ".split()
BASE = dict(enumerate(BASE_TOKENS))
EXTENDED = inventory.extend_vocab(BASE)
EXT_IDS = inventory.token_ids(EXTENDED)
LETTERS = inventory.letter_vocab()
LETTER_IDS = inventory.token_ids(LETTERS)
CANONICAL = {"о": ["o"], "а": ["a"], "е": ["ɛ", "e"], "и": ["i"], "у": ["u"], "ы": ["ɨ"], "э": ["ɛ"], "ю": ["u"], "я": ["a"], "ё": ["o"]}


def resolve(text: str):
    """Разобрать текст с корпусными метками; словарь не нужен, все метки в тексте."""
    class NoDictionary:
        def lookup(self, letters: str):
            return None

    return resolve_stress(parse_text(text), NoDictionary())


def costs() -> align.CostModel:
    """Ручные таблицы: у ударной буквы есть редукции и второй полный аллофон, у безударной — полные гласные."""
    stressed = {
        "а": {"a": 70, "ɐ": 20, "ə": 10},
        "о": {"o": 70, "ɐ": 20, "ə": 10},
        "е": {"e": 70, "ɛ": 15, "ɪ": 15},
        "и": {"i": 75, "ɪ": 25},
        "у": {"u": 70, "ʊ": 30},
        "ы": {"ɨ": 85, "ɪ": 15},
        "я": {"a": 65, "æ": 20, "ə": 15},
        "ё": {"o": 70, "ɵ": 30},
    }
    unstressed = {
        "а": {"ə": 50, "ɐ": 35, "a": 15},
        "о": {"ə": 50, "ɐ": 35, "o": 15},
        "е": {"ɪ": 55, "ə": 30, "e": 15},
        "и": {"ɪ": 75, "i": 25},
        "у": {"ʊ": 75, "u": 25},
        "ы": {"ɨ": 60, "ɪ": 40},
        "я": {"ə": 45, "ɐ": 35, "a": 20},
        "ё": {"o": 80, "ɵ": 20},
    }
    return align.CostModel(stressed, unstressed)


def phone(text: str, tokens: list[str]):
    return labels.phone_target([EXT_IDS[token] for token in tokens], BASE, EXT_IDS, resolve(text), CANONICAL, costs())


def phone_base(base: list[int], text: str):
    return labels.phone_target(base, BASE, EXT_IDS, resolve(text), CANONICAL, costs())


def letter(text: str):
    return labels.letter_target(resolve(text), LETTER_IDS)


def letters_of(ids: list[int]) -> list[str]:
    return [LETTERS[index] for index in ids]


def tokens_of(ids: list[int]) -> list[str]:
    return [EXTENDED[index] for index in ids]


class PhoneTargetTest(unittest.TestCase):
    def test_stressed_full_vowel_keeps_its_allophone(self):
        ids, status, counts = phone("с+обака", ["s̪", "o", "b", "ɐ", "k", "ə"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["s̪", "o\u0301", "b", "ɐ", "k", "ə"])
        self.assertEqual(counts, {"stress_full_kept": 1})
        # Аллофонная разница ударной «е» сохраняется: e и ɛ — разные ударные токены.
        ids, _, _ = phone("л+ес", ["ɫ", "e", "s̪"])
        self.assertEqual(tokens_of(ids), ["ɫ", "e\u0301", "s̪"])
        ids, _, _ = phone("ш+ест", ["ʂ", "ɛ", "s̪", "t̪"])
        self.assertEqual(EXTENDED[ids[1]], "ɛ\u0301")

    def test_unmarked_tokens_are_untouched(self):
        base = [EXT_IDS[token] for token in ["d̪", "ə", "m", "k", "o", "t̪"]]
        ids, status, counts = phone_base(base, "дом кот")
        self.assertEqual(status, "ok")  # односложные слова без меток — реплика разрешена
        self.assertEqual(ids, base)
        self.assertEqual(counts, {})

    def test_missing_or_extra_unstressed_vowel_does_not_exclude(self):
        # «со́лнцем»: «е» почти не произнесено, base его не выдал; «дом» — base вставил лишнюю редукцию.
        ids, status, counts = phone("с+олнцем", ["s̪", "o", "n̪", "m"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["s̪", "o\u0301", "n̪", "m"])
        self.assertEqual(counts, {"stress_full_kept": 1})
        ids, status, _ = phone("д+ом", ["d̪", "ə", "o", "m"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["d̪", "ə", "o\u0301", "m"])

    def test_reduced_vowel_at_stressed_position_keeps_quality(self):
        ids, status, counts = phone("сад+у", ["s̪", "ɐ", "d̪", "ʊ"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["s̪", "ɐ", "d̪", "ʊ\u0301"])
        self.assertEqual(counts, {"stress_reduced_kept": 1})
        # Другая редукция сохраняется так же: ɪ → ɪ́.
        ids, _, counts = phone("с+ила", ["s̪", "ɪ", "ɫ", "ɐ"])
        self.assertEqual(tokens_of(ids), ["s̪", "ɪ\u0301", "ɫ", "ɐ"])
        self.assertEqual(counts, {"stress_reduced_kept": 1})

    def test_full_vowel_off_the_letter_table_becomes_modal(self):
        ids, status, counts = phone("м+яту", ["m", "æ", "t̪", "ʊ"])  # «æ» для ударной «я» — вне таблицы
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["m", "a\u0301", "t̪", "ʊ"])
        self.assertEqual(counts, {"stress_offtable": 1})

    def test_impossible_pair_at_stress_excludes(self):
        # Ударная «е» в виде «a», и соседняя согласная не та: пары «е → a» нет в таблицах,
        # второй опоры нет — ставить ударный токен не рискнем.
        ids, status, _ = phone("л+есом", ["ɫ", "a", "d̪", "ə", "m"])
        self.assertIsNone(ids)
        self.assertEqual(status, "stress_ambiguous")

    def test_impossible_pair_with_both_consonants_is_corrected(self):
        # Та же «a» на месте ударной «е», но «л» слева и «с» справа на месте: это ошибка base
        # в качестве гласной, а позиция ударения известна — токен заменяется каноническим.
        ids, status, counts = phone("л+есом", ["ɫ", "a", "s̪", "ə", "m"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["ɫ", "ɛ\u0301", "s̪", "ə", "m"])  # модальный токен буквы — первый в таблице
        self.assertEqual(counts, {"stress_offtable": 1, "stress_rare_pair": 1})

    def test_deleted_stressed_vowel_of_multisyllable_excludes(self):
        # «до́мик»: base не выдал ударную «о», единственная гласная достаётся «и».
        ids, status, _ = phone("д+омик", ["d̪", "m", "j", "i", "k"])
        self.assertIsNone(ids)
        self.assertEqual(status, "stress_deleted")

    def test_ambiguous_stress_excludes(self):
        # «за́мок»: base потерял все согласные и выдал «ɐ ɐ». Опоры нет ни у одной редукции,
        # и «ударная на второй + первая лишняя» стоит почти столько же, сколько верный путь.
        ids, status, _ = phone("з+амок", ["ɐ", "ɐ"])
        self.assertIsNone(ids)
        self.assertEqual(status, "stress_ambiguous")

    def test_consonants_disambiguate_identical_reductions(self):
        # «со́бака» → «s̪ ɐ ɐ k ə»: по одним гласным ударную не найти, но «s̪» слева привязывает
        # первую редукцию к ударной «о», а «k» — вторую к безударной «а».
        ids, status, counts = phone("с+обака", ["s̪", "ɐ", "ɐ", "k", "ə"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["s̪", "ɐ\u0301", "ɐ", "k", "ə"])
        self.assertEqual(counts, {"stress_reduced_kept": 1})
        # Без поправки за согласные та же реплика неоднозначна.
        model = align.CostModel(costs().stressed, costs().unstressed, anchor_cost=(0.0, 0.0, 0.0))
        ids, status, _ = labels.phone_target([EXT_IDS[t] for t in ["s̪", "ɐ", "ɐ", "k", "ə"]], BASE, EXT_IDS, resolve("с+обака"), CANONICAL, model)
        self.assertIsNone(ids)
        self.assertEqual(status, "stress_ambiguous")

    def test_unk_excludes_phone_target_only(self):
        ids, status, _ = phone("с+обака", ["s̪", "o", "b", "[UNK]", "k", "ə"])
        self.assertIsNone(ids)
        self.assertEqual(status, "unk")

    def test_monosyllable_gets_stress_only_on_full_vowel(self):
        ids, _, counts = phone("д+ом", ["d̪", "o", "m"])
        self.assertEqual(tokens_of(ids), ["d̪", "o\u0301", "m"])
        self.assertEqual(counts, {"mono_full_marked": 1})
        ids, _, counts = phone("д+ом", ["d̪", "ə", "m"])  # редукция в односложном слове остаётся
        self.assertEqual(tokens_of(ids), ["d̪", "ə", "m"])
        self.assertEqual(counts, {"mono_reduced_kept": 1})
        ids, _, counts = phone("дом", ["d̪", "o", "m"])  # без метки — как дала база
        self.assertEqual(tokens_of(ids), ["d̪", "o", "m"])
        self.assertEqual(counts, {})

    def test_ambiguous_monosyllable_is_left_unmarked_not_excluded(self):
        # «май»: base выдал «a a»; «м» слева указывает на первую, и метка ставится на неё.
        ids, status, counts = phone("м+ай", ["m", "a", "a"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["m", "a\u0301", "a"])
        self.assertEqual(counts, {"mono_full_marked": 1})
        # «лес» → «a», и правая согласная не та: для односложного слова метка необязательна —
        # реплика остаётся, токены base не тронуты.
        ids, status, counts = phone("л+ес", ["ɫ", "a", "d̪"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["ɫ", "a", "d̪"])
        self.assertEqual(counts, {"mono_ambiguous_kept": 1})

    def test_monosyllable_without_vowel_in_output_keeps_utterance(self):
        # «не́ было́»: base не выдал гласную «не» — для односложного слова ставить нечего,
        # а ударная гласная многосложного слова стоит на своём месте.
        ids, status, counts = phone("н+е б+ыло", ["n̪", "ɨ", "ə"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["n̪", "ɨ\u0301", "ə"])
        self.assertEqual(counts, {"mono_deleted_kept": 1, "stress_full_kept": 1})

    def test_yo_is_stressed_without_letter_token(self):
        ids, status, _ = phone("+ёлка", ["j", "o", "ɫ", "k", "ɐ"])
        self.assertEqual(status, "ok")
        self.assertEqual(tokens_of(ids), ["j", "o\u0301", "ɫ", "k", "ɐ"])

    def test_foreign_and_unresolved_reject_everything(self):
        result = labels.make_labels([], BASE, EXT_IDS, LETTER_IDS, resolve("12 с+обака"), CANONICAL, costs())
        self.assertIsNone(result.phone)
        self.assertIsNone(result.letter)
        self.assertEqual(result.phone_status, "foreign")
        self.assertEqual(result.letter_status, "foreign")
        result = labels.make_labels([], BASE, EXT_IDS, LETTER_IDS, resolve("собака"), CANONICAL, costs())  # нет метки и словаря
        self.assertIsNone(result.phone)
        self.assertIsNone(result.letter)
        self.assertEqual(result.phone_status, "unresolved")
        self.assertEqual(result.letter_status, "unresolved")


class VowelContextTest(unittest.TestCase):
    def test_expected_consonants_around_each_vowel(self):
        # «со́бака ёл+ка съ+ел»: стык слов, «й» перед ё, разделительный «ъ».
        contexts = labels.vowel_context(resolve("с+обака +ёлка съ+ел"))
        self.assertEqual(contexts, [
            (frozenset("с"), frozenset("б")),
            (frozenset("б"), frozenset("к")),
            (frozenset("к"), frozenset({align.NOTHING, "й"})),  # следующее слово начинается с «ё»: глайд или ничего
            (frozenset({align.NOTHING, "й"}), frozenset("л")),  # «ё» после гласной: глайд или ничего
            (frozenset("к"), frozenset("с")),  # «а» в конце слова, следующее слово начинается с согласной
            (frozenset({align.NOTHING, "й", "с"}), frozenset("л")),  # после разделительного «ъ»
        ])

    def test_vowel_collision_and_utterance_edges(self):
        contexts = labels.vowel_context(resolve("+оус я+ма"))
        self.assertEqual(contexts, [
            (frozenset({align.NOTHING}), frozenset({align.NOTHING})),  # начало реплики, стык гласных
            (frozenset({align.NOTHING}), frozenset("с")),
            (frozenset({"й", "с"}), frozenset("м")),  # «я» в начале слова после согласной
            (frozenset("м"), frozenset({align.NOTHING})),  # конец реплики
        ])

    def test_base_neighbors_skip_vowels(self):
        neighbors = labels.vowel_neighbors(["s̪", "ɐ", "ə", "k", "j", "o"])
        self.assertEqual(neighbors, [("s̪", None), (None, "k"), ("j", None)])  # гласная — не опора, глайд «j» — опора
        self.assertTrue(align.agrees(frozenset({align.NOTHING, "й"}), "j"))
        self.assertFalse(align.agrees(frozenset("с"), "j"))


class LetterTargetTest(unittest.TestCase):
    def test_letters_with_stress_marks_and_boundaries(self):
        ids, status = letter("Соб+ака беж+ит")
        self.assertEqual(status, "ok")
        self.assertEqual(letters_of(ids), list("со") + ["б", "а\u0301"] + list("ка") + ["|"] + list("беж") + ["и\u0301"] + ["т"])
        self.assertEqual(LETTERS[ids[0]], "с")  # без границы в начале
        self.assertEqual(LETTERS[ids[-1]], "т")  # и в конце

    def test_yo_hard_sign_hyphen(self):
        ids, status = letter("Ёлка-в+есы съ+ел")
        self.assertEqual(status, "ok")
        self.assertEqual(letters_of(ids), list("ёлка") + ["|"] + list("в") + ["е\u0301"] + list("сы") + ["|"] + list("съ") + ["е\u0301"] + ["л"])

    def test_mark_next_to_yo_is_a_label_conflict(self):
        # «ё» всегда ударная: метка корпуса на другой гласной того же слова — конфликт разметки.
        ids, status = letter("ёлк+а")
        self.assertIsNone(ids)
        self.assertEqual(status, "label_conflict")

    def test_unmarked_monosyllable_is_plain(self):
        ids, status = letter("дом")
        self.assertEqual(status, "ok")
        self.assertEqual(letters_of(ids), list("дом"))

    def test_foreign_and_unresolved(self):
        ids, status = letter("12 дом")
        self.assertIsNone(ids)
        self.assertEqual(status, "foreign")
        ids, status = letter("собака")
        self.assertIsNone(ids)
        self.assertEqual(status, "unresolved")


class MakeLabelsTest(unittest.TestCase):
    def test_aggregates_statuses_and_counts(self):
        base = [EXT_IDS[token] for token in ["s̪", "o", "b", "ɐ", "k", "ə", "|", "d̪", "ə", "m"]]
        result = labels.make_labels(base, BASE, EXT_IDS, LETTER_IDS, resolve("с+обака д+ом"), CANONICAL, costs())
        self.assertEqual(result.phone_status, "ok")
        self.assertEqual(result.letter_status, "ok")
        self.assertEqual(result.counts, {"stress_full_kept": 1, "mono_reduced_kept": 1})

    def test_missing_pseudo_keeps_letter_target(self):
        result = labels.make_labels(None, BASE, EXT_IDS, LETTER_IDS, resolve("с+обака д+ом"), CANONICAL, costs())
        self.assertIsNone(result.phone)
        self.assertEqual(result.phone_status, "no_pseudo")
        self.assertIsNotNone(result.letter)
        self.assertEqual(result.letter_status, "ok")

    def test_strict_summary(self):
        results = [
            labels.LabelResult(phone=[1], letter=[2], phone_status="ok", letter_status="ok", counts={"stress_full_kept": 1}),
            labels.LabelResult(phone=None, letter=[2], phone_status="stress_deleted", letter_status="ok"),
            labels.LabelResult(phone=None, letter=None, phone_status="unresolved", letter_status="unresolved"),
            labels.LabelResult(phone=None, letter=None, phone_status="foreign", letter_status="foreign"),
        ]
        summary = labels.summary(results)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["letter_ok"], 2)
        self.assertEqual(summary["phone_ok"], 1)
        self.assertEqual(summary["phone_status"], {"ok": 1, "stress_deleted": 1, "unresolved": 1, "foreign": 1})
        self.assertEqual(summary["letter_status"], {"ok": 2, "unresolved": 1, "foreign": 1})
        self.assertEqual(summary["counts"], {"stress_full_kept": 1})


if __name__ == "__main__":
    unittest.main()
