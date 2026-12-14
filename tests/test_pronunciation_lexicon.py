"""Тесты лексикона: разбиение цели на слова, lookup, ударение и OOV."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import align, inventory  # noqa: E402
from stress_audio_qa.mobile.lexicon import (  # noqa: E402
    Entry,
    PronunciationLexicon,
    expected_phones,
    normalize_word,
    resolved_from_letters,
    segment_utterance,
    structural_divergence,
    text_to_expected,
    text_to_expected_ex,
    word_stress,
)
from stress_audio_qa.text_stress import parse_text  # noqa: E402


def costs() -> align.CostModel:
    stressed = {
        "а": {"a": 90, "æ": 10}, "о": {"o": 90}, "е": {"e": 80, "ɛ": 20},
        "и": {"i": 90}, "у": {"u": 90}, "ы": {"ɨ": 90}, "э": {"ɛ": 90},
        "ю": {"u": 90}, "я": {"a": 90}, "ё": {"o": 90},
    }
    unstressed = {
        "а": {"a": 40, "ɐ": 40, "ə": 20}, "о": {"o": 30, "ɐ": 40, "ə": 30},
        "е": {"e": 30, "ɪ": 70}, "и": {"i": 30, "ɪ": 70}, "у": {"u": 30, "ʊ": 70},
        "ы": {"ɨ": 30, "ɪ": 70}, "э": {"ɛ": 60, "ɪ": 40}, "ю": {"u": 40, "ʊ": 60},
        "я": {"a": 40, "ɪ": 60}, "ё": {"o": 90},
    }
    return align.CostModel(stressed, unstressed)


PHONES = {
    "b": 0, "a": 1, "p": 2, "j": 3, "m": 4, "o": 5, "s": 6, "t": 7,
    "ɐ": 8, "dʲ": 9, "i": 10, "n̪": 11, "z": 12, "v": 13, "ɵ": 14,
    "d": 15, "ɨ": 16, "l": 17, "k": 18, "e": 19,
}
PHONE_TOKENS = {index: token for token, index in PHONES.items()}
LETTERS = inventory.token_ids(inventory.letter_vocab())


def letters(*tokens: str) -> list[int]:
    return [LETTERS[token] for token in tokens]


class LexiconTests(unittest.TestCase):
    def test_normalize_word(self) -> None:
        self.assertEqual(normalize_word("Ёлка"), "елка")
        self.assertEqual(normalize_word("О́сень"), "осень")
        self.assertEqual(normalize_word(""), "")

    def test_resolved_from_letters(self) -> None:
        resolved = resolved_from_letters(("б", "а", "|", "п", "а\u0301"))
        self.assertEqual(len(resolved.words), 2)
        self.assertEqual(resolved.words[0].letters, "ба")
        self.assertEqual(resolved.words[1].letters, "па")
        self.assertEqual(resolved.words[1].stress, (True,))

    def test_word_stress_marks_are_per_vowel(self) -> None:
        # Метки идут по гласным: «молоко́» — третья гласная, а не третья буква.
        word = parse_text("молоко\u0301")[0]
        self.assertEqual(word_stress(word), 2)
        resolved = resolved_from_letters(("м", "о", "л", "о", "к", "о\u0301"))
        self.assertEqual(word_stress(resolved.words[0]), 2)
        self.assertEqual(word_stress(parse_text("ёлка")[0]), 0)

    def test_segment_two_words(self) -> None:
        result = segment_utterance(
            letters("б", "а", "|", "п", "а"),
            [PHONES["b"], PHONES["a"], PHONES["p"], PHONES["a"]],
            letter_id_to_token={index: token for token, index in LETTERS.items()},
            phone_id_to_token=PHONE_TOKENS,
            costs=costs(),
        )
        self.assertEqual([item.word for item in result], ["ба", "па"])
        self.assertEqual(result[0].phones, ("b", "a"))
        self.assertEqual(result[1].phones, ("p", "a"))

    def test_segment_iotated_word_keeps_glide(self) -> None:
        result = segment_utterance(
            letters("я\u0301"),
            [PHONES["j"], PHONES["a"]],
            letter_id_to_token={index: token for token, index in LETTERS.items()},
            phone_id_to_token=PHONE_TOKENS,
            costs=costs(),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].word, "я")
        self.assertEqual(result[0].phones, ("j", "a"))
        self.assertEqual(result[0].stress, 0)
        self.assertEqual(result[0].stressed, 1)

    def test_segment_consonant_cluster(self) -> None:
        result = segment_utterance(
            letters("м", "о", "с", "т"),
            [PHONES["m"], PHONES["o"], PHONES["s"], PHONES["t"]],
            letter_id_to_token={index: token for token, index in LETTERS.items()},
            phone_id_to_token=PHONE_TOKENS,
            costs=costs(),
        )
        self.assertEqual(result[0].phones, ("m", "o", "s", "t"))

    def test_lookup_requires_unambiguous_stress(self) -> None:
        lexicon = PronunciationLexicon([
            Entry("ба", 0, ("b", "a"), 0, 5),
            Entry("ба", 1, ("b", "a"), 1, 3),
        ])
        self.assertIsNone(lexicon.lookup("ба"))
        self.assertEqual(lexicon.lookup("ба", 1).stressed, 1)
        self.assertEqual(lexicon.lookup("Ба́", 0).stressed, 0)

    def test_lookup_single_variant_without_stress(self) -> None:
        lexicon = PronunciationLexicon([Entry("па", 0, ("p", "a"), 0, 7)])
        self.assertEqual(lexicon.lookup("па").phones, ("p", "a"))

    def test_lookup_marked_word_with_unmarked_key_takes_text_stress(self) -> None:
        # Слово из CV-корпуса хранится без метки (ключ -1), а в проверяемом
        # тексте ударение проставлено. Это не OOV: телефоны словарные, ударение —
        # из текста.
        entry = Entry("один", -1, ("ɐ", "dʲ", "i", "n̪"), -1, 528)
        lexicon = PronunciationLexicon([entry])
        found = lexicon.lookup("Оди\u0301н", 1)
        self.assertIsNotNone(found)
        self.assertEqual(found.phones, entry.phones)
        self.assertEqual(found.stress, 1)
        self.assertEqual(found.stressed, -1)
        phones = expected_phones(found, dict(PHONES))
        self.assertEqual([item.stress for item in phones], [0, -1, 1, -1])

    def test_lookup_marked_word_ignores_garbage_minority(self) -> None:
        # «перед»: 241 без метки против 1 варианта с ударением на вторую
        # гласную (ошибка выравнивания). Метка из текста не должна делать
        # слово OOV из-за мусорного варианта.
        lexicon = PronunciationLexicon([
            Entry("перед", -1, ("p", "i", "r", "i", "d"), -1, 241),
            Entry("перед", 1, ("p", "i", "r", "i", "d"), 3, 1),
        ])
        found = lexicon.lookup("пе\u0301ред", 0)
        self.assertIsNotNone(found)
        self.assertEqual(found.stress, 0)
        self.assertEqual(found.phones, ("p", "i", "r", "i", "d"))

    def test_lookup_rejects_stress_out_of_range(self) -> None:
        lexicon = PronunciationLexicon([Entry("ба", -1, ("b", "a"), -1, 3)])
        self.assertIsNone(lexicon.lookup("ба", 1))

    def test_lookup_dominant_variant(self) -> None:
        # «его»: 2 841 против 1 мусорного выравнивания. Без метки такой
        # омограф раньше становился OOV.
        lexicon = PronunciationLexicon([
            Entry("его", 1, ("j", "i", "v", "o"), 3, 2841),
            Entry("его", 0, ("o", "b", "a"), 0, 1),
        ])
        self.assertIsNone(lexicon.lookup("его"))
        found = lexicon.lookup("его", dominant=True)
        self.assertIsNotNone(found)
        self.assertEqual(found.stress, 1)

    def test_lookup_dominant_requires_clear_margin(self) -> None:
        lexicon = PronunciationLexicon([
            Entry("замок", 0, ("z", "a", "m", "o", "k"), 1, 5),
            Entry("замок", 1, ("z", "a", "m", "o", "k"), 3, 3),
        ])
        self.assertIsNone(lexicon.lookup("замок", dominant=True))

    def test_text_to_expected_marked_phrase_not_oov(self) -> None:
        lexicon = PronunciationLexicon([Entry("один", -1, ("ɐ", "dʲ", "i", "n̪"), -1, 528)])
        phones, words, unknown = text_to_expected("Оди\u0301н", lexicon, dict(PHONES))
        self.assertEqual(unknown, [])
        self.assertEqual([word.text for word in words], ["один"])
        self.assertEqual([item.stress for item in phones], [0, -1, 1, -1])

    def test_text_to_expected_marks_explicit_stress(self) -> None:
        lexicon = PronunciationLexicon([Entry("один", -1, ("ɐ", "dʲ", "i", "n̪"), -1, 528)])
        marked, _, _ = text_to_expected("Оди\u0301н", lexicon, dict(PHONES))
        plain, _, _ = text_to_expected("один", lexicon, dict(PHONES))
        self.assertTrue(all(item.stress_explicit for item in marked))
        self.assertFalse(any(item.stress_explicit for item in plain))

    def test_text_to_expected_clitic_has_no_stress(self) -> None:
        # «из» в потоке речи безударен: редукция [из] → [ɪс] не ошибка.
        lexicon = PronunciationLexicon([Entry("из", 0, ("i", "z"), 0, 90)])
        phones, _, unknown = text_to_expected("из", lexicon, dict(PHONES))
        self.assertEqual(unknown, [])
        self.assertEqual([item.stress for item in phones], [-1, -1])

    def test_text_to_expected_explicit_clitic_keeps_stress(self) -> None:
        # Явная метка сильнее списка клитик.
        lexicon = PronunciationLexicon([Entry("из", 0, ("i", "z"), 0, 90)])
        phones, _, unknown = text_to_expected("и\u0301з", lexicon, dict(PHONES))
        self.assertEqual(unknown, [])
        self.assertEqual([item.stress for item in phones], [1, -1])

    def test_text_to_expected_yo_uses_text_stress(self) -> None:
        lexicon = PronunciationLexicon([
            Entry("звезды", 0, ("z", "v", "ɵ", "z", "d", "ɨ"), 2, 30),
        ])
        phones, _, unknown = text_to_expected("звёзды", lexicon, dict(PHONES))
        self.assertEqual(unknown, [])
        self.assertEqual([item.stress for item in phones], [-1, -1, 1, -1, -1, 0])

    def test_text_to_expected(self) -> None:
        token_to_id = dict(PHONES)
        lexicon = PronunciationLexicon([
            Entry("ба", 0, ("b", "a"), 1, 5),
            Entry("па", 0, ("p", "a"), 1, 4),
        ])
        phones, words, unknown = text_to_expected("Ба́ па", lexicon, token_to_id)
        self.assertEqual(unknown, [])
        self.assertEqual([word.text for word in words], ["ба", "па"])
        self.assertEqual([word.start for word in words], [0, 2])
        self.assertEqual([item.stress for item in phones], [-1, 1, -1, 1])
        self.assertEqual([item.word for item in phones], [0, 0, 1, 1])
        self.assertTrue(phones[1].word_final)
        self.assertEqual(phones[0].next_token, "a")

    def test_text_to_expected_oov(self) -> None:
        lexicon = PronunciationLexicon([Entry("ба", 0, ("b", "a"), 1, 5)])
        phones, words, unknown = text_to_expected("ба́ кот", lexicon, dict(PHONES))
        self.assertEqual(unknown, [1])
        self.assertEqual(len(words), 2)
        self.assertEqual(len(phones), 2)

    def test_text_to_expected_g2p_fallback(self) -> None:
        # «кот» нет в словаре: rule-based G2P даёт k,o,t̪, слово оценивается,
        # но помечается source=g2p.
        token_to_id = dict(PHONES, **{"t̪": 20})
        lexicon = PronunciationLexicon([Entry("ба", 0, ("b", "a"), 1, 5)])
        phones, words, unknown, g2p = text_to_expected_ex(
            "кот", lexicon, token_to_id, oov_g2p=True,
        )
        self.assertEqual(unknown, [])
        self.assertEqual(g2p, [0])
        self.assertEqual([word.text for word in words], ["кот"])
        self.assertEqual(words[0].source, "g2p")
        self.assertEqual([phone.token for phone in phones], ["k", "o", "t̪"])
        self.assertTrue(all(phone.estimated for phone in phones))
        self.assertEqual([phone.stress for phone in phones], [-1, 1, -1])

    def test_text_to_expected_g2p_disabled_keeps_oov(self) -> None:
        token_to_id = dict(PHONES, **{"t̪": 20})
        lexicon = PronunciationLexicon([Entry("ба", 0, ("b", "a"), 1, 5)])
        _, words, unknown, g2p = text_to_expected_ex("кот", lexicon, token_to_id)
        self.assertEqual(unknown, [0])
        self.assertEqual(g2p, [])
        self.assertEqual(words[0].source, "lexicon")

    def test_text_to_expected_g2p_explicit_stress(self) -> None:
        # Явная метка в тексте уходит в G2P: безударная «о» редуцируется,
        # ударная остаётся полной.
        token_to_id = dict(PHONES, **{"t̪": 20})
        lexicon = PronunciationLexicon([Entry("ба", 0, ("b", "a"), 1, 5)])
        phones, _, unknown, g2p = text_to_expected_ex(
            "кото́м", lexicon, token_to_id, oov_g2p=True,
        )
        self.assertEqual(unknown, [])
        self.assertEqual(g2p, [0])
        self.assertEqual([phone.token for phone in phones], ["k", "a", "t̪", "o", "m"])
        self.assertEqual([phone.stress for phone in phones], [-1, 0, -1, 1, -1])

    def test_text_to_expected_g2p_unknown_phone_stays_oov(self) -> None:
        # «ещё» содержит ɕː, которого нет в карте токенов: оценить слово
        # нельзя, оно остаётся OOV, а не подменяется догадкой.
        token_to_id = dict(PHONES)
        lexicon = PronunciationLexicon([Entry("ба", 0, ("b", "a"), 1, 5)])
        phones, _, unknown, g2p = text_to_expected_ex(
            "ещё", lexicon, token_to_id, oov_g2p=True,
        )
        self.assertEqual(unknown, [0])
        self.assertEqual(g2p, [])
        self.assertEqual(len(phones), 0)

    def test_segment_monosyllable_stress_is_canonical(self) -> None:
        # Односложное слово без акута ударно на единственной гласной:
        # ключ всегда (слово, 0), а не (слово, -1).
        result = segment_utterance(
            letters("п", "а"),
            [PHONES["p"], PHONES["a"]],
            letter_id_to_token={index: token for token, index in LETTERS.items()},
            phone_id_to_token=PHONE_TOKENS,
            costs=costs(),
        )
        self.assertEqual(result[0].stress, 0)

    def test_text_to_expected_monosyllable_without_mark(self) -> None:
        lexicon = PronunciationLexicon([Entry("па", 0, ("p", "a"), 1, 7)])
        phones, words, unknown = text_to_expected("па", lexicon, dict(PHONES))
        self.assertEqual(unknown, [])
        self.assertEqual([item.stress for item in phones], [-1, 1])

    def test_expected_phones_derives_stressed_from_ordinal(self) -> None:
        entry = Entry("баба", 1, ("b", "a", "b", "a"), -1, 1)
        phones = expected_phones(entry, dict(PHONES))
        self.assertEqual([item.stress for item in phones], [-1, 0, -1, 1])

    def test_expected_phones_unknown_stress_stays_unknown(self) -> None:
        entry = Entry("баба", -1, ("b", "a", "b", "a"), -1, 1)
        phones = expected_phones(entry, dict(PHONES))
        self.assertEqual([item.stress for item in phones], [-1, -1, -1, -1])

    def test_expected_phones_unknown_token(self) -> None:
        entry = Entry("ба", 0, ("b", "a"), 1, 1)
        self.assertIsNone(expected_phones(entry, {"b": 0}))


class RareEntryGateTests(unittest.TestCase):
    """Редкий вход со сдвинутой границей слова заменяется G2P-оценкой."""

    @staticmethod
    def token_to_id() -> dict[str, int]:
        mapping = dict(PHONES)
        for token in ("r", "vʲ", "rʲ", "u", "ɕː", "ɫ", "ə", "æ", "ʉ", "ɪ"):
            mapping.setdefault(token, 100 + len(mapping))
        return mapping

    def test_contaminated_single_observation_uses_g2p(self) -> None:
        # «проверяющий» из одного выравнивания потерял p r ɐ и получил «вы»
        # от соседнего слова: v ɨ vʲ ɪ r æ j ʉ ɕː ɪ j.
        lexicon = PronunciationLexicon([Entry(
            "проверяющий", 2,
            ("v", "ɨ", "vʲ", "ɪ", "r", "æ", "j", "ʉ", "ɕː", "ɪ", "j"),
            5, 1,
        )])
        phones, words, unknown, g2p = text_to_expected_ex(
            "Проверя́ющий", lexicon, self.token_to_id(), oov_g2p=True,
        )
        self.assertEqual(unknown, [])
        self.assertEqual(g2p, [0])
        self.assertEqual(words[0].source, "g2p")
        self.assertEqual([phone.token for phone in phones[:3]], ["p", "r", "a"])
        self.assertTrue(all(phone.estimated for phone in phones))

    def test_good_rare_entry_stays_lexicon(self) -> None:
        # Согласный скелет совпадает с G2P: редукция гласных — не повод
        # отбрасывать единственное наблюдение.
        lexicon = PronunciationLexicon([Entry(
            "молоко", 2, ("m", "ə", "ɫ", "ɐ", "k", "o"), 5, 1,
        )])
        phones, words, unknown, g2p = text_to_expected_ex(
            "молоко́", lexicon, self.token_to_id(), oov_g2p=True,
        )
        self.assertEqual(unknown, [])
        self.assertEqual(g2p, [])
        self.assertEqual(words[0].source, "lexicon")
        self.assertEqual([phone.token for phone in phones], ["m", "ə", "ɫ", "ɐ", "k", "o"])

    def test_three_observations_are_trusted(self) -> None:
        lexicon = PronunciationLexicon([Entry(
            "проверяющий", 2,
            ("v", "ɨ", "vʲ", "ɪ", "r", "æ", "j", "ʉ", "ɕː", "ɪ", "j"),
            5, 3,
        )])
        _, words, _, g2p = text_to_expected_ex(
            "Проверя́ющий", lexicon, self.token_to_id(), oov_g2p=True,
        )
        self.assertEqual(g2p, [])
        self.assertEqual(words[0].source, "lexicon")

    def test_gate_is_disabled_without_g2p(self) -> None:
        lexicon = PronunciationLexicon([Entry(
            "проверяющий", 2,
            ("v", "ɨ", "vʲ", "ɪ", "r", "æ", "j", "ʉ", "ɕː", "ɪ", "j"),
            5, 1,
        )])
        phones, words, _, g2p = text_to_expected_ex(
            "Проверя́ющий", lexicon, self.token_to_id(), oov_g2p=False,
        )
        self.assertEqual(g2p, [])
        self.assertEqual(words[0].source, "lexicon")
        self.assertEqual(phones[0].token, "v")

    def test_structural_divergence_ignores_vowel_reduction(self) -> None:
        # Гласные полные/редуцированные — не структурное расхождение.
        self.assertLess(structural_divergence(
            ("m", "ə", "ɫ", "ɐ", "k", "o"), ("m", "a", "ɫ", "a", "k", "o"),
        ), 0.30)

    def test_structural_divergence_catches_lost_vowels(self) -> None:
        # «аггеева»: согласный скелет тот же, но потеряны две гласные и
        # начало слова — граница слова была сдвинута.
        self.assertGreaterEqual(structural_divergence(
            ("ɟ", "e", "j", "v", "ə"), ("a", "ɟ", "e", "j", "e", "v", "a"),
        ), 0.30)

    def test_structural_divergence_catches_short_contamination(self) -> None:
        # «эй» → одно наблюдение ``ɪ`` вместо ``e j``.
        self.assertGreaterEqual(
            structural_divergence(("ɪ",), ("e", "j")), 0.30,
        )


if __name__ == "__main__":
    unittest.main()
