from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.ruaccent import RuAccent  # noqa: E402
from stress_audio_qa.text_stress import (  # noqa: E402
    parse_text,
    render_acute,
    resolve_stress,
)


def words_of(text: str) -> list[tuple[str, tuple[bool, ...]]]:
    return [(word.letters, word.marks) for word in parse_text(text) if not word.foreign]


class ParseTest(unittest.TestCase):
    def test_ruslan_acute_after_vowel(self):
        self.assertEqual(
            words_of("С трево́жным чу́вством беру́сь я́ за́ перо́."),
            [
                ("с", ()),
                ("тревожным", (False, True, False)),
                ("чувством", (True, False)),
                ("берусь", (False, True)),
                ("я", (True,)),
                ("за", (True,)),
                ("перо", (False, True)),
            ],
        )

    def test_betterset_plus_before_vowel(self):
        self.assertEqual(
            words_of("+Автор объясн+яет, что +если в+ы хот+ите восстанов+ить."),
            [
                ("автор", (True, False)),
                ("объясняет", (False, False, True, False)),
                ("что", (False,)),
                ("если", (True, False)),
                ("вы", (True,)),
                ("хотите", (False, True, False)),
                ("восстановить", (False, False, False, True)),
            ],
        )

    def test_hyphen_is_a_word_boundary(self):
        self.assertEqual(words_of("что́-то и по-мо́ему"), [("что", (True,)), ("то", (False,)), ("и", (False,)), ("по", (False,)), ("моему", (True, False, False))])

    def test_uppercase_is_folded_but_yo_is_kept(self):
        self.assertEqual(words_of("ЁЛКА и ЙОД"), [("ёлка", (False, False)), ("и", (False,)), ("йод", (False,))])

    def test_foreign_tokens_are_flagged_and_separate(self):
        parsed = parse_text("В 2023 году, MossFormer2 и α.")
        self.assertEqual(
            [(word.letters, word.foreign) for word in parsed],
            [("в", False), ("2023", True), ("году", False), ("mossformer2", True), ("и", False), ("α", True)],
        )

    def test_punctuation_only_tokens_are_dropped(self):
        self.assertEqual(words_of("— Да… «Да»! (Да); Да?"), [("да", (False,))] * 4)

    def test_stray_plus_marks_word_as_bad(self):
        self.assertEqual(words_of("+кто"), [("кто", (False,))])
        self.assertTrue(parse_text("+кто")[0].bad_mark)
        self.assertTrue(parse_text("слово+ было")[0].bad_mark)

    def test_acute_on_consonant_is_bad(self):
        parsed = parse_text("т́о-то")
        self.assertTrue(parsed[0].bad_mark)
        self.assertFalse(parsed[1].bad_mark)

    def test_two_marks_in_one_word_are_kept(self):
        self.assertEqual(words_of("м+ашин+о"), [("машино", (True, False, True))])

    def test_render_acute(self):
        self.assertEqual(render_acute("перо", 1), "перо́")
        self.assertEqual(render_acute("я", 0), "я́")
        with self.assertRaises(ValueError):
            render_acute("перо", 2)
        with self.assertRaises(ValueError):
            render_acute("дм", 0)


class FakeDictionary:
    """Минимальный словарь для правил разрешения ударения."""

    def __init__(self) -> None:
        self.data = {
            "тревожным": (1, False),
            "чувством": (0, False),
            "берусь": (1, False),
            "перо": (1, False),
            "замок": (None, True),
            "машина": (0, False),
            "слово": (0, False),
            "автобус": (0, False),
            "объясняет": (2, False),
        }

    def lookup(self, letters: str):
        from stress_audio_qa.ruaccent import AccentEntry

        entry = self.data.get(letters)
        if entry is None:
            return None
        position, homograph = entry
        if position is None:
            return AccentEntry((0, 1), True)
        return AccentEntry((position,), homograph)


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.dictionary = FakeDictionary()

    def test_corpus_marks_resolve_with_agreement(self):
        resolved = resolve_stress(parse_text("трево́жным чу́вством"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual([(w.letters, w.stress, w.source) for w in resolved.words], [
            ("тревожным", (False, True, False), "corpus"),
            ("чувством", (True, False), "corpus"),
        ])

    def test_corpus_mark_disagreeing_with_dictionary_is_a_conflict(self):
        resolved = resolve_stress(parse_text("тре́вожным"), self.dictionary)
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "label_conflict")
        self.assertEqual(resolved.problems, (("тревожным", "label_conflict"),))

    def test_homograph_resolved_by_corpus_mark(self):
        resolved = resolve_stress(parse_text("з+амок"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual(resolved.words[0].stress, (True, False))
        self.assertEqual(resolved.words[0].source, "corpus")

    def test_homograph_without_corpus_mark_is_unresolved(self):
        resolved = resolve_stress(parse_text("замок"), self.dictionary)
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "unresolved")

    def test_dictionary_backfills_unmarked_word(self):
        resolved = resolve_stress(parse_text("МАШИНА, автобус"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual([(w.stress, w.source) for w in resolved.words], [((True, False, False), "dictionary")] * 2)

    def test_unknown_polysyllable_is_unresolved(self):
        resolved = resolve_stress(parse_text("глокая"), self.dictionary)
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "unresolved")

    def test_yo_is_always_stressed(self):
        resolved = resolve_stress(parse_text("Ёлка, трёхэтажный"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual([(w.letters, w.stress, w.source) for w in resolved.words], [
            ("ёлка", (True, False), "yo"),
            ("трёхэтажный", (True, False, False, False), "yo"),
        ])

    def test_corpus_mark_away_from_yo_is_a_conflict(self):
        resolved = resolve_stress(parse_text("ёлка́"), self.dictionary)
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "label_conflict")

    def test_monosyllable_without_mark_stays_unmarked(self):
        resolved = resolve_stress(parse_text("в дом, на стол и я"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual([(w.letters, w.stress, w.source) for w in resolved.words], [
            ("в", (), "none"),
            ("дом", (False,), "unmarked"),
            ("на", (False,), "unmarked"),
            ("стол", (False,), "unmarked"),
            ("и", (False,), "unmarked"),
            ("я", (False,), "unmarked"),
        ])

    def test_marked_monosyllable_is_corpus(self):
        resolved = resolve_stress(parse_text("я́ за́ перо́м"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual([w.source for w in resolved.words], ["corpus"] * 3)

    def test_two_marks_in_one_word_is_rejected(self):
        resolved = resolve_stress(parse_text("м+ашин+о"), self.dictionary)
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "multi_mark")

    def test_foreign_and_bad_mark_words(self):
        resolved = resolve_stress(parse_text("MossFormer2"), self.dictionary)
        self.assertTrue(resolved.ok)
        self.assertTrue(resolved.words[0].foreign)
        resolved = resolve_stress(parse_text("слово+ было"), self.dictionary)
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "bad_mark")

    def test_letter_only_predicate(self):
        self.assertTrue(resolve_stress(parse_text("дом, стол!"), self.dictionary).letters_only)
        self.assertFalse(resolve_stress(parse_text("дом 2023"), self.dictionary).letters_only)
        self.assertFalse(resolve_stress(parse_text("дом x"), self.dictionary).letters_only)


class RuAccentTest(unittest.TestCase):
    def test_lookup_kinds(self):
        dictionary = RuAccent.from_dicts(
            accents={"мама": "м+ама", "замок": "з+амок", "автобус": "авт+об+ус", "слон": "сло́н"},
            omographs={"замок": ["з+амок", "зам+ок"]},
            yo_words={"автоколеса": "автокол+ёса"},
        )
        self.assertEqual(dictionary.lookup("мама").positions, (0,))
        self.assertFalse(dictionary.lookup("мама").homograph)
        self.assertTrue(dictionary.lookup("замок").homograph)
        self.assertEqual(sorted(dictionary.lookup("замок").positions), [0, 1])
        self.assertEqual(dictionary.lookup("автобус").positions, (1, 2))
        self.assertEqual(dictionary.lookup("автоколеса").positions, (3,))
        self.assertIsNone(dictionary.lookup("слон"))  # «+» нет — запись пропущена
        self.assertIsNone(dictionary.lookup("избушками"))

    def test_stats(self):
        dictionary = RuAccent.from_dicts(accents={"а": "а+а?", "б": "+б"}, omographs={}, yo_words={})
        self.assertEqual(dictionary.stats["skipped"], 2)


if __name__ == "__main__":
    unittest.main()
