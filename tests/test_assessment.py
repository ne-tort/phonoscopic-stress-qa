"""Тесты отчёта: таймкоды, замены, пропуски, лишняя речь и перестановка."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.evaluation import Segment  # noqa: E402
from stress_audio_qa.mobile.assessment import (  # noqa: E402
    ExpectedPhone,
    ExpectedWord,
    _evidence,
    assess,
)
from phone_fixtures import BLANK, VOCAB, path, posteriors  # noqa: E402

B, A, P, T, I, O, SCHWA = 0, 1, 2, 3, 4, 5, 6


def word(text: str, phones: list[ExpectedPhone]) -> list[ExpectedWord]:
    return [ExpectedWord(text, 0, len(phones))]


def phone(token: str, token_id: int, *, stress: int = -1, final: bool = False, next_token: str | None = None, word_index: int = 0) -> ExpectedPhone:
    return ExpectedPhone(token, token_id, word_index, stress=stress, word_final=final, next_token=next_token)


def report(path_tokens: list[int], phones: list[ExpectedPhone], words: list[ExpectedWord], stress: np.ndarray | None = None, **kwargs):
    probabilities, log_probs = posteriors(path_tokens)
    if stress is None:
        stress = np.full(len(path_tokens), -4.0)
    return assess(
        probabilities, log_probs, phones, words,
        frame_ms=20.0, stress_probabilities=stress, id_to_token=VOCAB, **kwargs,
    )


class AssessmentTests(unittest.TestCase):
    def clean(self):
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, final=True),
        ]
        stress = np.full(7, -4.0)
        stress[4:6] = 4.0
        return report(path([B, A]), phones, word("ба", phones), stress=stress)

    def test_clean_report(self) -> None:
        result = self.clean()
        self.assertEqual(result["status"], "OK")
        self.assertEqual([row["status"] for row in result["phones"]], ["ok", "ok"])
        self.assertEqual(result["words"][0]["status"], "ok")
        self.assertEqual(result["words"][0]["stress_expected"], 1)
        self.assertEqual(result["words"][0]["stress_observed"], 1)
        self.assertTrue(result["words"][0]["stress_correct"])
        self.assertEqual(result["timecodes"]["words"][0]["start_ms"], 20.0)
        self.assertEqual(result["timecodes"]["words"][0]["end_ms"], 120.0)
        self.assertFalse(result["verdict"]["calibrated"])

    def test_single_same_class_substitution_is_a_warning(self) -> None:
        # Одиночная замена внутри класса на записи из десятков телефонов —
        # статистически неотличима от ошибки модели (3,7 % телефонов на CV),
        # поэтому это предупреждение, а не провал записи.
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, final=True),
        ]
        result = report(path([B, I]), phones, word("ба", phones))
        self.assertEqual(result["phones"][1]["status"], "substitution")
        issue = next(issue for issue in result["issues"] if issue["type"] == "substitution")
        self.assertEqual(issue["severity"], "warning")
        self.assertEqual(result["counts"]["substitutions_error"], 0)
        self.assertEqual(result["verdict"]["pronunciation"], "ok")
        self.assertEqual(result["status"], "OK")

    def test_class_mismatch_substitution_is_an_error(self) -> None:
        # Согласный на месте гласного — уже не аллофонная замена, а ошибка.
        probabilities = np.zeros((3, 91))
        probabilities[:, P] = 0.45
        probabilities[:, I] = 0.50
        probabilities[:, BLANK] = 0.05
        log_probs = np.log(np.maximum(probabilities, 1e-12))
        phones = [phone("p", P, final=True)]
        result = assess(
            probabilities, log_probs, phones, word("п", phones),
            frame_ms=20.0, id_to_token=VOCAB,
        )
        self.assertEqual(result["phones"][0]["status"], "substitution")
        self.assertEqual(result["phones"][0]["reason"], "class_mismatch")
        self.assertEqual(result["counts"]["substitutions_error"], 1)
        self.assertEqual(result["verdict"]["pronunciation"], "ISSUES")
        self.assertEqual(result["status"], "ISSUES")

    def test_two_substitutions_in_one_word_are_an_error(self) -> None:
        # Две замены в одном слове — согласованная порча слова, а не шум.
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, next_token="p"),
            phone("p", P, next_token="i"),
            phone("i", I, stress=0, final=True),
        ]
        result = report(path([B, I, P, O]), phones, word("бапи", phones))
        self.assertGreaterEqual(result["counts"]["substitutions"], 2)
        self.assertGreaterEqual(result["counts"]["substitutions_error"], 2)
        self.assertEqual(result["verdict"]["pronunciation"], "ISSUES")

    def test_reduction_is_not_an_issue(self) -> None:
        phones = [phone("o", O, stress=0, final=True)]
        result = report(path([SCHWA]), phones, word("о", phones))
        self.assertEqual(result["phones"][0]["status"], "ok")
        self.assertEqual(result["phones"][0]["reason"], "reduction")
        self.assertEqual(result["status"], "OK")

    def test_missing_word(self) -> None:
        phones = [
            phone("b", B, next_token="a", word_index=0),
            phone("a", A, stress=1, final=True, word_index=0),
            phone("p", P, next_token="i", word_index=1),
            phone("i", I, stress=1, final=True, word_index=1),
        ]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("пи", 2, 4)]
        result = report(path([B, A]), phones, words)
        self.assertEqual(result["words"][1]["status"], "missing")
        self.assertEqual(result["counts"]["missing_words"], 1)
        self.assertIn("missing_word", [issue["type"] for issue in result["issues"]])
        self.assertEqual(result["verdict"]["completeness"], "ISSUES")

    def test_partial_word(self) -> None:
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, final=True),
            phone("p", P, next_token="i"),
            phone("i", I, stress=1, final=True),
        ]
        words = [ExpectedWord("бапи", 0, 4)]
        result = report(path([B, A]), phones, words)
        self.assertEqual(result["words"][0]["status"], "partial")
        self.assertEqual(result["counts"]["partial_words"], 1)
        self.assertEqual(result["counts"]["partial_words_error"], 1)
        self.assertEqual(result["counts"]["skipped_phones"], 2)
        self.assertEqual(result["verdict"]["completeness"], "ISSUES")

    def test_single_skipped_phone_of_long_word_is_a_warning(self) -> None:
        # Потеря одного телефона из пяти — шум выравнивания; ошибкой полноты
        # считается потеря двух и более телефонов или больше половины короткого
        # слова.
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, next_token="p"),
            phone("p", P, next_token="i"),
            phone("i", I, stress=1, next_token="t"),
            phone("t", T, final=True),
        ]
        words = [ExpectedWord("бапит", 0, 5)]
        result = report(path([B, A, P, I]), phones, words)
        self.assertEqual(result["words"][0]["status"], "partial")
        self.assertEqual(result["counts"]["partial_words"], 1)
        self.assertEqual(result["counts"]["partial_words_error"], 0)
        issue = next(issue for issue in result["issues"] if issue["type"] == "partial_word")
        self.assertEqual(issue["severity"], "warning")
        self.assertEqual(result["verdict"]["completeness"], "ok")
        self.assertEqual(result["status"], "OK")

    def test_single_skipped_phone_of_short_word_is_a_warning(self) -> None:
        # Один пропуск из двух телефонов даёт coverage ровно 0,5 — это ещё
        # шум выравнивания (клитики «из», «от», «то» в TTS-записях), а не
        # потеря слова: ошибка начинается со второго пропуска.
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, final=True),
        ]
        words = [ExpectedWord("ба", 0, 2)]
        result = report(path([B]), phones, words)
        self.assertEqual(result["words"][0]["status"], "partial")
        self.assertEqual(result["counts"]["partial_words"], 1)
        self.assertEqual(result["counts"]["partial_words_error"], 0)
        issue = next(issue for issue in result["issues"] if issue["type"] == "partial_word")
        self.assertEqual(issue["severity"], "warning")
        self.assertEqual(result["verdict"]["completeness"], "ok")

    def test_single_free_segment_is_not_extra_speech(self) -> None:
        # Одинокий сегмент свободного декода в blank-регионе — ошибка
        # распознавания/шум, а не лишнее слово: на чистой речи такие
        # регионы есть почти в каждой реплике.
        phones = [phone("b", B, next_token="a"), phone("a", A, stress=1, final=True)]
        result = report([BLANK, B, B, BLANK, A, A, BLANK, I, I, I], phones, word("ба", phones))
        self.assertEqual(result["counts"]["extra_runs"], 0)
        self.assertNotIn("extra_speech", [issue["type"] for issue in result["issues"]])
        self.assertEqual(result["verdict"]["completeness"], "ok")
        self.assertEqual(result["status"], "OK")

    def test_extra_speech_by_free_decode_insertions(self) -> None:
        # Дублированное слово: путь Viterbi «съедает» повторы как свои кадры,
        # но свободный декод видит их второй раз — серия из трёх токенов.
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, next_token="p"),
            phone("p", P, final=True),
        ]
        free = [
            Segment(B, 0, 2), Segment(A, 2, 4), Segment(P, 4, 6),
            Segment(B, 6, 8), Segment(A, 8, 10), Segment(P, 10, 12),
        ]
        result = report(path([B, A, P]), phones, word("бап", phones), free_segments=free)
        issue = next(issue for issue in result["issues"] if issue.get("reason") == "free_decode_insertions")
        self.assertEqual(issue["observed"], ["b", "a", "p"])
        self.assertEqual(issue["start_ms"], 0.0)
        self.assertEqual(issue["end_ms"], 120.0)
        self.assertEqual(result["counts"]["extra_runs"], 1)

    def test_single_unmatched_free_token_is_not_extra_speech(self) -> None:
        # Один непарный токен — замена/ошибка распознавания, а не лишнее слово.
        phones = [phone("b", B, next_token="a"), phone("a", A, stress=1, final=True)]
        free = [Segment(B, 0, 2), Segment(A, 2, 4), Segment(I, 4, 6)]
        result = report(path([B, A]), phones, word("ба", phones), free_segments=free)
        self.assertNotIn("free_decode_insertions", [issue.get("reason") for issue in result["issues"]])

    def test_two_unmatched_free_tokens_are_extra_speech(self) -> None:
        # Серия из двух непарных токенов — уже вставка, а не одиночный сбой.
        phones = [phone("b", B, next_token="a"), phone("a", A, stress=1, final=True)]
        free = [Segment(B, 0, 2), Segment(A, 2, 4), Segment(I, 4, 6), Segment(O, 6, 8)]
        result = report(path([B, A]), phones, word("ба", phones), free_segments=free)
        issue = next(issue for issue in result["issues"] if issue.get("reason") == "free_decode_insertions")
        self.assertEqual(issue["observed"], ["i", "o"])
        self.assertEqual(result["counts"]["extra_runs"], 1)

    def test_evidence_prefers_phone_over_blank(self) -> None:
        # Спан в 1–2 кадра, где путь стоит на blank: observed должен быть
        # лучшим телефоном, а не «[BLANK]», иначе тишина выглядит заменой.
        probabilities = np.zeros((2, 91))
        probabilities[0, BLANK] = 0.80
        probabilities[0, A] = 0.15
        probabilities[0, B] = 0.05
        probabilities[1, BLANK] = 0.80
        probabilities[1, A] = 0.10
        probabilities[1, B] = 0.10
        log_probs = np.log(np.maximum(probabilities, 1e-12))
        row = _evidence(
            probabilities, log_probs, (0, 2), phone("b", B), None, VOCAB, 20.0, BLANK,
        )
        self.assertEqual(row["observed"], "a")
        self.assertEqual(row["blank_posterior"], 0.8)
        self.assertEqual(row["observed_posterior"], 0.125)

    def test_out_of_order(self) -> None:
        phones = [
            phone("b", B, next_token="a", word_index=0),
            phone("a", A, stress=1, final=True, word_index=0),
            phone("p", P, next_token="i", word_index=1),
            phone("i", I, stress=1, final=True, word_index=1),
        ]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("пи", 2, 4)]
        result = report(path([P, I, B, A]), phones, words)
        self.assertEqual(result["words"][0]["status"], "out_of_order")
        self.assertEqual(result["counts"]["out_of_order_words"], 1)
        self.assertIn("out_of_order", [issue["type"] for issue in result["issues"]])

    def test_unknown_word_gives_unknown(self) -> None:
        phones = [phone("b", B, next_token="a"), phone("a", A, stress=1, final=True)]
        words = [ExpectedWord("ба", 0, 2), ExpectedWord("неизвестно", 2, 2)]
        result = report(path([B, A]), phones, words, unknown_words=[1])
        self.assertEqual(result["words"][1]["status"], "unknown")
        self.assertEqual(result["verdict"]["completeness"], "UNKNOWN")
        self.assertEqual(result["status"], "UNKNOWN")
        self.assertEqual(result["coverage"], 0.5)

    def test_single_oov_in_long_record_does_not_erase_verdict(self) -> None:
        # Один OOV на пять слов (покрытие 0,8) — слово unknown, но запись
        # проверена: остальные четыре слова в порядке.
        phones = [
            phone("b", B, next_token="a", word_index=0),
            phone("a", A, final=True, word_index=0),
            phone("p", P, next_token="a", word_index=1),
            phone("a", A, final=True, word_index=1),
            phone("b", B, next_token="a", word_index=2),
            phone("a", A, final=True, word_index=2),
            phone("p", P, next_token="a", word_index=3),
            phone("a", A, final=True, word_index=3),
        ]
        words = [
            ExpectedWord("ба", 0, 2),
            ExpectedWord("па", 2, 4),
            ExpectedWord("ба", 4, 6),
            ExpectedWord("па", 6, 8),
            ExpectedWord("неизвестно", 8, 8),
        ]
        result = report(path([B, A, P, A, B, A, P, A]), phones, words, unknown_words=[4])
        self.assertEqual(result["words"][4]["status"], "unknown")
        self.assertEqual(result["coverage"], 0.8)
        self.assertEqual(result["verdict"]["completeness"], "ok")
        self.assertEqual(result["status"], "OK")
        self.assertIn("unknown_word", [issue["type"] for issue in result["issues"]])

    def test_oov_interval_masks_free_decode_run(self) -> None:
        # Свободный декод OOV-слова не должен становиться «лишней речью»:
        # серия внутри оценочного интервала OOV маскируется.
        phones = [phone("b", B, final=True)]
        words = [ExpectedWord("ба", 0, 1), ExpectedWord("дарсовом", 1, 1)]
        free = [Segment(T, 4, 5), Segment(P, 5, 6), Segment(T, 6, 7)]
        result = report(
            path([B], trail=10), phones, words, unknown_words=[1], free_segments=free,
        )
        self.assertEqual(result["counts"]["extra_runs"], 0)

    def test_insertion_outside_oov_interval_still_detected(self) -> None:
        # Настоящая вставка вне OOV-слова по-прежнему ловится.
        phones = [phone("b", B, final=True)]
        words = [ExpectedWord("ба", 0, 1), ExpectedWord("дарсовом", 1, 1)]
        free = [Segment(T, 1, 2), Segment(P, 2, 3), Segment(T, 3, 4)]
        result = report(
            path([B], trail=10), phones, words, unknown_words=[1], free_segments=free,
        )
        self.assertEqual(result["counts"]["extra_runs"], 1)

    def test_no_expected_phones(self) -> None:
        result = report(path([B]), [], [])
        self.assertEqual(result["status"], "UNKNOWN")
        self.assertEqual(result["reason"], "no_expected_phones")

    def test_stress_position_mismatch(self) -> None:
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, stress=1, next_token="b"),
            phone("b", B, next_token="a"),
            phone("a", A, stress=0, final=True),
        ]
        stress = np.full(len(path([B, A, B, A])), -4.0)
        stress[10:12] = 4.0  # вторая «а» звучит ударнее
        stress[4:6] = -4.0
        result = report(path([B, A, B, A]), phones, word("баба", phones), stress=stress)
        self.assertEqual(result["words"][0]["stress_expected"], 1)
        self.assertEqual(result["words"][0]["stress_observed"], 3)
        self.assertFalse(result["words"][0]["stress_correct"])
        self.assertIn("stress", [issue["type"] for issue in result["issues"]])

    def test_g2p_word_class_mismatch_stays_warning(self) -> None:
        # G2P-телефоны — оценка, а не эталон: даже грубая замена на таком
        # слове не проваливает запись, а остаётся предупреждением.
        probabilities = np.zeros((3, 91))
        probabilities[:, P] = 0.45
        probabilities[:, A] = 0.50
        probabilities[:, BLANK] = 0.05
        log_probs = np.log(np.maximum(probabilities, 1e-12))
        phones = [phone("p", P, final=True)]
        words = [ExpectedWord("п", 0, 1, "g2p")]
        result = assess(
            probabilities, log_probs, phones, words,
            frame_ms=20.0, id_to_token=VOCAB,
        )
        issue = next(issue for issue in result["issues"] if issue["type"] == "substitution")
        self.assertEqual(issue["severity"], "warning")
        self.assertEqual(issue["source"], "g2p")
        self.assertEqual(result["counts"]["substitutions_error"], 0)
        self.assertEqual(result["status"], "OK")

    def test_g2p_word_partial_is_warning(self) -> None:
        # Половина слова «съедена»: для лексикона это ошибка полноты, для
        # G2P-оценки — только предупреждение.
        phones = [
            phone("b", B, next_token="a"),
            phone("a", A, next_token="b"),
            phone("b", B, next_token="a"),
            phone("a", A, final=True),
        ]
        words = [ExpectedWord("баба", 0, 4, "g2p")]
        result = report(path([B, A]), phones, words)
        self.assertEqual(result["words"][0]["status"], "partial")
        self.assertEqual(result["counts"]["partial_words_error"], 0)
        self.assertEqual(result["verdict"]["completeness"], "ok")

    def test_g2p_present_makes_extra_speech_warning(self) -> None:
        # Свободный декод видит лишние токены, но рядом есть G2P-слово:
        # неполное знание текста не даёт права проваливать запись.
        phones = [phone("b", B, next_token="a"), phone("a", A, stress=1, final=True)]
        words = [ExpectedWord("ба", 0, 2, "g2p")]
        free = [Segment(B, 0, 2), Segment(A, 2, 4), Segment(I, 4, 6), Segment(O, 6, 8)]
        result = report(path([B, A]), phones, words, free_segments=free)
        issue = next(issue for issue in result["issues"] if issue.get("reason") == "free_decode_insertions")
        self.assertEqual(issue["severity"], "warning")
        self.assertEqual(result["counts"]["extra_runs_error"], 0)
        self.assertEqual(result["status"], "OK")

    def test_words_must_cover_phones(self) -> None:
        phones = [phone("b", B)]
        with self.assertRaises(ValueError):
            report(path([B]), phones, [ExpectedWord("ба", 0, 2)])

    def test_mismatched_stress_length(self) -> None:
        phones = [phone("b", B)]
        with self.assertRaises(ValueError):
            report(path([B]), phones, word("б", phones), stress=np.zeros(3))


if __name__ == "__main__":
    unittest.main()
