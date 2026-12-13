from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa.diff import diff_words, letter_ops, match_of  # noqa: E402
from stress_audio_qa.qa.text import expected_words  # noqa: E402
from stress_audio_qa.qa.types import FreeLetter, FreeWord, QaOptions  # noqa: E402


def free(text: str, start: int = 0) -> FreeWord:
    letters = tuple(
        FreeLetter(char, char, start + index, start + index + 1, 0.0, None, None, False)
        for index, char in enumerate(text)
    )
    return FreeWord(text, letters, start, start + len(text))


def statuses(text: str, recognized: list[str]) -> list[tuple[str, str | None, str | None]]:
    rows = diff_words(list(expected_words(text, QaOptions()).words), [free(item) for item in recognized])
    return [(row.status, row.expected_text, row.recognized_text) for row in rows]


class LetterOpsTests(unittest.TestCase):
    def test_letter_ops_marks_substitution(self) -> None:
        distance, ops = letter_ops("привет", "привит")
        self.assertEqual(distance, 1)
        self.assertEqual([op["op"] for op in ops], ["equal"] * 4 + ["substitute", "equal"])


class DiffWordsTests(unittest.TestCase):
    def test_exact(self) -> None:
        self.assertEqual(statuses("привет мир", ["привет", "мир"]), [("exact", "привет", "привет"), ("exact", "мир", "мир")])

    def test_substituted(self) -> None:
        self.assertEqual(statuses("привет", ["привит"]), [("substituted", "привет", "привит")])

    def test_missing(self) -> None:
        self.assertEqual(statuses("привет мир", ["привет"]), [("exact", "привет", "привет"), ("missing", "мир", None)])

    def test_extra(self) -> None:
        self.assertEqual(statuses("привет", ["привет", "мир"]), [("exact", "привет", "привет"), ("extra", None, "мир")])

    def test_merged_boundary(self) -> None:
        self.assertEqual(
            statuses("при вет", ["привет"]),
            [("boundary_merged", "при", "привет"), ("boundary_merged", "вет", "привет")],
        )

    def test_split_boundary(self) -> None:
        self.assertEqual(
            statuses("привет", ["при", "вет"]),
            [("boundary_split", "привет", "привет"), ("boundary_split", None, "при")],
        )

    def test_different_merge_is_not_boundary(self) -> None:
        rows = statuses("при вет", ["привит"])
        self.assertEqual({status for status, _, _ in rows}, {"missing", "substituted"})
        self.assertNotIn("boundary_merged", {status for status, _, _ in rows})

    def test_unsupported(self) -> None:
        self.assertEqual(
            statuses("привет 123", ["привет"]),
            [("exact", "привет", "привет"), ("unsupported", "123", None)],
        )

    def test_shift_with_missing_word_stays_aligned(self) -> None:
        """Один пропуск не сдвигает цепочку: похожие слова остаются друг напротив друга."""
        text = "Крепкий пинок, прилетевший по заднице, чуть не заставил меня окончательно распластаться."
        recognized = [
            "кребкий", "пиног", "прилитевший", "позаднице", "чуть", "не",
            "заставил", "меня", "акончательно", "распластаться",
        ]
        self.assertEqual(
            statuses(text, recognized),
            [
                ("substituted", "крепкий", "кребкий"),
                ("substituted", "пинок", "пиног"),
                ("substituted", "прилетевший", "прилитевший"),
                ("boundary_merged", "по", "позаднице"),
                ("boundary_merged", "заднице", "позаднице"),
                ("exact", "чуть", "чуть"),
                ("exact", "не", "не"),
                ("exact", "заставил", "заставил"),
                ("exact", "меня", "меня"),
                ("substituted", "окончательно", "акончательно"),
                ("exact", "распластаться", "распластаться"),
            ],
        )

    def test_rewrapped_boundary(self) -> None:
        self.assertEqual(
            statuses("смачных ударов", ["с", "мачныхударов"]),
            [("boundary_rewrapped", "смачных", "с"), ("boundary_rewrapped", "ударов", "мачныхударов")],
        )

    def test_match_of(self) -> None:
        rows = diff_words(list(expected_words("привет мир", QaOptions()).words), [free("привет"), free("мир")])
        self.assertEqual(match_of(rows, 1).recognized_text, "мир")
        self.assertIsNone(match_of(rows, 2))


if __name__ == "__main__":
    unittest.main()
