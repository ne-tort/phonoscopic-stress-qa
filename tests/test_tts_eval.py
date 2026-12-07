"""Оценка анализатора на TTS-корпусах: эталон из отправленного текста, выравнивание буквенной
головы (слипшиеся и разорванные слова), сводки по наборам и исходы пар «одна рамка — две метки»."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import evaluation, tts_eval  # noqa: E402
from stress_audio_qa.inference import Transcription, Vowel, Word  # noqa: E402
from stress_audio_qa.text_stress import VOWELS, render_acute  # noqa: E402


class _Dictionary:
    def __init__(self, table: dict[str, tuple[int, ...]]) -> None:
        self.table = table

    def lookup(self, letters: str) -> object | None:
        positions = self.table.get(letters)
        return None if positions is None else type("Entry", (), {"positions": positions, "homograph": len(positions) > 1})()


def vowel(letter: str, stressed: bool = False) -> Vowel:
    margin = 2.0 if stressed else -0.5
    return Vowel(letter, stressed, margin, -0.3, letter, stressed, margin, -0.3, 0.8 if stressed else -0.4)


def output_word(letters: str, stressed: int) -> Word:
    return Word(letters, [vowel(char, index == stressed) for index, char in enumerate(char for char in letters if char in VOWELS)])


def shown(word: Word) -> str:
    return render_acute(word.letters, [vowel.letter_stressed for vowel in word.vowels].index(True))


def result(clip: str, word: str, expected: int, decision: int | None, **fields) -> tts_eval.WordResult:
    values = {"set": "average", "voice": "a", "group": "", "target": False, "n_vowels": 2, "status": "ok"}
    values.update(fields)
    return tts_eval.WordResult(clip_id=clip, corpus="t", word=word, expected=expected, phone_forced=decision, **values)


class ReferenceTests(unittest.TestCase):
    def test_marks_of_the_sent_text_are_the_reference(self) -> None:
        resolved = tts_eval.reference("Он сказа́л све́жо и ушёл.")
        self.assertTrue(resolved.ok)
        stressed = [(word.letters, word.stress.index(True)) for word in resolved.words if len(word.stress) >= 2]
        self.assertEqual(stressed, [("сказал", 1), ("свежо", 0), ("ушёл", 1)])

    def test_unmarked_multisyllabic_word_rejects_the_clip(self) -> None:
        resolved = tts_eval.reference("Он сказал свежо и ушёл.")
        self.assertFalse(resolved.ok)
        self.assertEqual(resolved.status, "unresolved")
        self.assertEqual(resolved.problems, (("сказал", "unresolved"), ("свежо", "unresolved")))

    def test_dictionary_fills_the_frame_but_never_vetoes_a_mark(self) -> None:
        dictionary = _Dictionary({"сказал": (1,), "белки": (1,), "горы": (0, 1)})
        resolved = tts_eval.reference("Он сказал бе́лки и ушёл.", dictionary)
        self.assertTrue(resolved.ok)
        self.assertEqual([(word.letters, word.stress.index(True), word.source) for word in resolved.words if len(word.stress) >= 2], [("сказал", 1, "dictionary"), ("белки", 0, "corpus"), ("ушёл", 1, "yo")])
        unmarked = tts_eval.reference("Он сказал белки горы.", dictionary)
        self.assertEqual((unmarked.status, unmarked.problems), ("homograph", (("горы", "homograph"),)))
        self.assertFalse(tts_eval.reference("Он сказал <emphasis>бе́лки</emphasis> и ушёл.", dictionary).status != "ok")

    def test_partial_reference_skips_an_unmarked_word_instead_of_rejecting_the_clip(self) -> None:
        dictionary = _Dictionary({"сказал": (1,), "горы": (0, 1)})
        resolved = tts_eval.reference("Он сказал горы и ушёл.", dictionary, partial=True)
        self.assertTrue(resolved.ok)
        self.assertEqual(
            [(word.letters, word.stress, word.source) for word in resolved.words if len(word.stress) >= 2],
            [("сказал", (False, True), "dictionary"), ("горы", (True, False), "unmarked"), ("ушёл", (False, True), "yo")],
        )
        self.assertEqual(resolved.problems, (("горы", "homograph"),))

    def test_partial_reference_still_rejects_a_clip_without_evaluable_words(self) -> None:
        resolved = tts_eval.reference("Он сказал свежо.", partial=True)
        self.assertFalse(resolved.ok)
        self.assertEqual((resolved.status, resolved.problems), ("unmarked", (("сказал", "unresolved"), ("свежо", "unresolved"))))
        self.assertFalse(tts_eval.reference("Он сказа́л +жизнь.", partial=True).ok)
        self.assertEqual(tts_eval.reference("Он сказа́л +жизнь.", partial=True).status, "bad_mark")


class LetterEvidenceTests(unittest.TestCase):
    def score_words(self, text: str, words: list[Word], expected: list[tuple[str, int]]) -> list[tts_eval.WordResult]:
        clip = tts_eval.Clip("clip", "test", "voice", text, Path("clip.wav"))
        resolved = tts_eval.reference(text)
        scores = [
            evaluation.WordScore("clip", letters, stress, sum(char in VOWELS for char in letters), "corpus", False, "ok", ["a"] * 0, [], [], (), ())
            for letters, stress in expected
        ]
        transcription = Transcription((), " ".join(shown(word) for word in words), tuple(words))
        return list(tts_eval.build_words(clip, resolved, scores, transcription))

    def test_merged_output_words_keep_their_letter_evidence(self) -> None:
        results = self.score_words("По у́зкой тропи́нке", [output_word("поузкой", 1), output_word("тропинке", 1)], [("узкой", 0), ("тропинке", 1)])
        self.assertEqual([result.word for result in results], ["узкой", "тропинке"])
        self.assertEqual([result.letter_status for result in results], ["ok", "ok"])
        self.assertEqual([result.letter_strict for result in results], [0, 1])
        self.assertEqual([result.letter_correct for result in results], [True, True])
        self.assertEqual(results[0].output_word, "поу́зкой")

    def test_consonant_substitution_does_not_break_a_vowel_slot(self) -> None:
        results = self.score_words("медальо́н", [output_word("медальйон", 2)], [("медальон", 2)])
        self.assertEqual(results[0].letter_status, "ok")
        self.assertEqual(results[0].letter_forced, 2)

    def test_inserted_or_deleted_vowel_is_reported_not_scored(self) -> None:
        inserted = self.score_words("медальо́н", [output_word("медалион", 3)], [("медальон", 2)])
        deleted = self.score_words("медальо́н", [output_word("медльон", 1)], [("медальон", 2)])
        self.assertEqual(inserted[0].letter_status, "unaligned")
        self.assertIsNone(inserted[0].letter_forced)
        self.assertEqual(deleted[0].letter_status, "unaligned")

    def test_vowel_replaced_by_consonant_is_unaligned(self) -> None:
        results = self.score_words("медальо́н", [output_word("медальрн", 1)], [("медальон", 2)])
        self.assertEqual(results[0].letter_status, "unaligned")

    def test_stressed_monosyllable_is_not_taken_for_the_next_word(self) -> None:
        """Знак ударения — не буква: «о́н» из одной гласной не должен открыть счёт многосложных слов."""
        letters, vowels, shown = tts_eval.output_letters(Transcription((), "о́н сказа́л и", (output_word("сказал", 1),)))
        self.assertEqual((letters, shown), ("онсказали", ["о́н", "сказа́л", "и"]))
        self.assertEqual([vowel is not None for vowel in vowels], [False, False, False, False, True, False, True, False, False])

    def test_yo_is_a_stressed_letter_even_without_a_mark(self) -> None:
        """Буквенная голова не ставит знак на «ё»: слово решается по самой букве, а не по максимуму запаса."""
        clip = tts_eval.Clip("clip", "test", "voice", "ушёл", Path("clip.wav"))
        resolved = tts_eval.reference(clip.text)
        score = evaluation.WordScore("clip", "ушёл", 1, 2, "yo", False, "ok", ["ʊ", "o"], [False, True], [-1.0, -0.2], [0.3, 2.0], (0, 1), (0.1, 0.9))
        word = Word("ушёл", [vowel("у"), vowel("ё")])
        result = tts_eval.build_words(clip, resolved, [score], Transcription((), "ушёл", (word,)))[0]
        self.assertEqual((result.letter_forced, result.letter_strict, result.letter_correct), (1, 1, True))


class NotationTests(unittest.TestCase):
    def test_apostrophe_and_capital_notations_become_acute(self) -> None:
        self.assertEqual(tts_eval.normalize_marks("Он сказал бро'ня и ушёл."), "Он сказал бро́ня и ушёл.")
        self.assertEqual(tts_eval.normalize_marks("Он сказал дОма и ушёл."), "Он сказал до́ма и ушёл.")

    def test_acute_and_sentence_capital_are_untouched(self) -> None:
        for text in ("Он сказа́л до́ма и ушёл.", "Он сказал дома и ушёл.", "Ёлка и ёж"):
            self.assertEqual(tts_eval.normalize_marks(text), text)


class WordResultTests(unittest.TestCase):
    def test_decisions_of_three_systems_and_pair_confidence(self) -> None:
        clip = tts_eval.Clip("clip", "test", "voice", "све́жо", Path("clip.wav"))
        resolved = tts_eval.reference(clip.text)
        score = evaluation.WordScore("clip", "свежо", 0, 2, "corpus", False, "ok", ["o", "o"], [False, True], [-1.0, -0.2], [0.3, 2.0], (0, 1), (0.1, 0.9))
        words = [output_word("свежо", 1)]
        result = tts_eval.build_words(clip, resolved, [score], Transcription((), shown(words[0]), tuple(words)))[0]
        self.assertEqual((result.phone_strict, result.phone_forced), (1, 1))
        self.assertEqual((result.letter_strict, result.letter_forced), (1, 1))
        self.assertEqual((result.heuristic_strict, result.heuristic_forced), (None, 1))
        self.assertEqual((result.expected, result.phone_correct, result.letter_correct), (0, False, False))
        self.assertAlmostEqual(result.confidence, -0.8)


class ReportTests(unittest.TestCase):
    def test_sets_are_summarised_separately_with_abstentions(self) -> None:
        results = [
            result("c1", "дома", 0, 0, phone_strict=0),
            result("c2", "горы", 1, 0, set="edge"),
            result("c3", "вести", 1, None, set="edge"),
            result("c4", " organ", 1, 1, set="edge", phone_strict=1),
        ]
        report = tts_eval.report(results)
        average = report["by_set"]["average"]["decisions"]["phone_forced"]
        self.assertEqual((average["correct"], average["decisions"], average["words"]), (1, 1, 1))
        edge = report["by_set"]["edge"]["decisions"]
        self.assertEqual((edge["phone_forced"]["correct"], edge["phone_forced"]["decisions"], edge["phone_forced"]["words"]), (1, 2, 3))
        self.assertEqual((edge["phone_strict"]["decisions"], edge["phone_strict"]["coverage"]), (1, round(1 / 3, 4)))
        kinds = sorted((failure["clip_id"], failure["kind"]) for failure in report["failures"])
        self.assertEqual(kinds, [("c2", "wrong"), ("c3", "abstained")])
        self.assertEqual(report["by_position"]["last"]["words"], 3)

    def test_unmarked_words_stay_out_of_accuracy_and_failures(self) -> None:
        results = [
            result("c1", "дома", 0, 0, phone_strict=0),
            result("c2", "горы", 1, 0, evaluable=False),
        ]
        report = tts_eval.report(results)
        self.assertEqual((report["all"]["words"], report["all"]["unmarked"]), (1, 1))
        self.assertEqual(report["all"]["decisions"]["phone_forced"]["decisions"], 1)
        self.assertEqual(report["failures"], [])

    def test_voice_and_position_breakdowns(self) -> None:
        results = [result("c1", "дома", 0, 0, voice="x"), result("c2", "горы", 1, 1, voice="y"), result("c3", " organ", 1, 0, voice="y", n_vowels=2)]
        report = tts_eval.report(results)
        self.assertEqual(report["by_voice"]["y"]["decisions"]["phone_forced"]["accuracy"], 0.5)
        self.assertEqual(report["by_set_voice"]["average"]["x"]["words"], 1)
        self.assertEqual(report["by_position"]["first"]["words"], 1)


class PairTests(unittest.TestCase):
    def test_both_one_none_and_heard_difference(self) -> None:
        results = [
            result("a0", "горы", 0, 0, voice="a", group="горы", target=True), result("a1", "горы", 1, 1, voice="a", group="горы", target=True),
            result("b0", "горы", 0, 0, voice="b", group="горы", target=True), result("b1", "горы", 1, 0, voice="b", group="горы", target=True),
            result("c0", "горы", 0, None, voice="c", group="горы", target=True), result("c1", "горы", 1, 1, voice="c", group="горы", target=True),
            result("d0", "горы", 0, 0, voice="d", group="горы", target=True),
            result("e0", "горы", 0, 0, voice="e", group="горы"),
        ]
        pairs = tts_eval.pair_report(results)
        self.assertEqual((pairs["pairs"], pairs["both_correct"], pairs["one_correct"], pairs["none_correct"]), (3, 1, 2, 0))
        self.assertEqual((pairs["incomplete"], pairs["differ"], pairs["sides_abstained"]), (1, 1, 1))

    def test_pair_classes_separate_synthesizer_from_analyzer(self) -> None:
        results = [
            result("a0", "горы", 0, 0, voice="a", group="горы", target=True), result("a1", "горы", 1, 1, voice="a", group="горы", target=True),  # оба верны
            result("b0", "горы", 0, 0, voice="b", group="горы", target=True), result("b1", "горы", 1, 0, voice="b", group="горы", target=True),  # оба клипа как сторона 0
            result("c0", "домами", 0, 0, voice="c", group="домами", target=True, n_vowels=3), result("c1", "домами", 2, 1, voice="c", group="домами", target=True, n_vowels=3),  # различаются, одно верно
            result("d0", "горы", 0, 1, voice="d", group="горы", target=True), result("d1", "горы", 1, 0, voice="d", group="горы", target=True),  # различаются, оба неверны
            result("e0", "горы", 0, None, voice="e", group="горы", target=True), result("e1", "горы", 1, 1, voice="e", group="горы", target=True),
            result("f0", "горы", 0, 0, voice="f", group="горы", target=True),
        ]
        rows = tts_eval.pair_classes(results)
        self.assertEqual([(row["group"], row["voice"], row["class"]) for row in rows], [
            ("горы", "a", "both_correct"), ("горы", "b", "same_side0"), ("горы", "d", "none_differ"), ("горы", "e", "abstained"), ("горы", "f", "incomplete"),
            ("домами", "c", "one_correct_differ"),
        ])
        self.assertEqual(rows[1]["decisions"], [0, 0])
        table = tts_eval.pair_table(results)
        self.assertEqual(table["all"]["pairs"], {"both_correct": 1, "same_side0": 1, "one_correct_differ": 1, "none_differ": 1, "abstained": 1, "incomplete": 1})
        self.assertEqual((table["by_voice"]["a"], table["by_group"]["домами"]["one_correct_differ"]), ({"both_correct": 1}, 1))


if __name__ == "__main__":
    unittest.main()
