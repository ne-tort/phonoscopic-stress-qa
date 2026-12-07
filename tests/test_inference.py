from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.ctc import greedy_segments  # noqa: E402
from stress_audio_qa.inventory import ACUTE, RUSSIAN_LETTERS, is_stressed, letter_blank_id, letter_vocab, stressed  # noqa: E402
from stress_audio_qa.inference import (  # noqa: E402
    align_by_time,
    batch_head_log_probs,
    batch_log_probs,
    greedy_tokens,
    load_ctc_model,
    make_batches,
    normalize,
    token_string,
    transcribe_stress,
    transcribe_waves,
    trim_cache,
    word_confidence,
    word_decision,
)
from stress_audio_qa.text_stress import VOWELS  # noqa: E402

TINY_VOCAB = {"a": 0, "b": 1, "|": 2, "[UNK]": 3, "x": 4, "[PAD]": 5}


def tiny_model_dir(root: Path) -> Path:
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(16, 16, 16, 16, 16),
        conv_stride=(5, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3),
        feat_extract_norm="layer",  # как у Phonoscopic (XLS-R): LayerNorm, а не GroupNorm
        vocab_size=6,
        pad_token_id=5,
    )
    directory = root / "tiny"
    Wav2Vec2ForCTC(config).save_pretrained(directory)
    (directory / "vocab.json").write_text(json.dumps(TINY_VOCAB), encoding="utf-8")
    return directory


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ctc = load_ctc_model(tiny_model_dir(Path(cls._tmp.name)), device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_load_reports_blank_and_vocab(self):
        self.assertEqual(self.ctc.blank_id, 5)
        self.assertEqual(self.ctc.vocab_size, 6)
        self.assertEqual(self.ctc.id_to_token[0], "a")

    def test_blank_comes_from_vocab_when_config_has_no_pad(self):
        from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

        source = tiny_model_dir(Path(self._tmp.name))
        config = Wav2Vec2Config.from_pretrained(source)
        config.pad_token_id = None
        directory = Path(self._tmp.name) / "no-pad"
        Wav2Vec2ForCTC(config).save_pretrained(directory)
        shuffled = {token: TINY_VOCAB[token] for token in ("[PAD]", "x", "a", "|", "b", "[UNK]")}  # порядок ключей в файле — не порядок id
        (directory / "vocab.json").write_text(json.dumps(shuffled), encoding="utf-8")
        self.assertEqual(load_ctc_model(directory, device="cpu").blank_id, 5)  # id токена [PAD], а не его позиция в файле

    def test_normalize_matches_hf_feature_extractor(self):
        from transformers import Wav2Vec2FeatureExtractor

        wave = np.sin(np.arange(1_000) * 0.03) * 0.3 + 0.1
        expected = Wav2Vec2FeatureExtractor(sampling_rate=16_000, do_normalize=True)(wave, sampling_rate=16_000).input_values[0]
        np.testing.assert_allclose(normalize(wave), expected, rtol=1e-6, atol=1e-6)
        with self.assertRaises(ValueError):
            normalize(np.zeros(0, dtype=np.float32))

    def test_batched_log_probs_equal_single_and_keep_own_frames(self):
        rng = np.random.default_rng(0)
        waves = [rng.normal(size=400).astype(np.float32), rng.normal(size=640).astype(np.float32)]
        frames = self.ctc.frame_lengths([len(w) for w in waves])
        batched = batch_log_probs(self.ctc, waves, autocast=False)
        self.assertEqual([lp.shape for lp in batched], [(frames[0], 6), (frames[1], 6)])
        for wave, lp in zip(waves, batched):
            single = batch_log_probs(self.ctc, [wave], autocast=False)[0]
            np.testing.assert_allclose(lp, single, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.exp(batched[0]).sum(axis=1), np.ones(frames[0]), rtol=1e-4)

    def test_greedy_tokens_match_greedy_segments(self):
        ids = [0, 0, 5, 0, 1, 1, 3, 2]
        log_probs = np.full((len(ids), 6), -20.0, dtype=np.float32)
        for frame, token_id in enumerate(ids):
            log_probs[frame, token_id] = 0.0
        self.assertEqual(greedy_tokens(log_probs, blank_id=5), [0, 0, 1, 3, 2])
        segments = greedy_segments(log_probs, self.ctc.id_to_token, blank_id=5)
        self.assertEqual(greedy_tokens(log_probs, 5), [segment["token_id"] for segment in segments])
        self.assertEqual(token_string(greedy_tokens(log_probs, 5), self.ctc.id_to_token), "a a b [UNK] |")

    def test_make_batches_respects_budgets_and_covers_all(self):
        lengths = [100, 400, 200, 50, 900, 300, 3000, 120]
        batches = make_batches(lengths, max_batch_size=3, max_batch_frames=1000)
        flat = sorted(index for batch in batches for index in batch)
        self.assertEqual(flat, list(range(len(lengths))))
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            if len(batch) > 1:  # одиночная реплика длиннее бюджета образует свой батч
                self.assertLessEqual(max(lengths[i] for i in batch) * len(batch), 1000)
        self.assertEqual(make_batches([10] * 7, max_batch_size=32, max_batch_frames=14_000), [list(range(7))])


class TrimCacheTest(unittest.TestCase):
    """Очистка кэша аллокатора: решение принимается по счётчикам, поэтому они подставные (GPU не нужен)."""

    GB = 2**30

    def counters(self, peak: float, reserved: float):
        import unittest.mock

        return unittest.mock.patch.multiple("torch.cuda", is_initialized=lambda: True, memory_allocated=lambda: 1.2 * self.GB, max_memory_allocated=lambda: peak * self.GB, memory_reserved=lambda: reserved * self.GB)

    def test_releases_cache_when_fragmentation_exceeds_the_margin(self):
        import torch
        import unittest.mock

        with self.counters(peak=2.3, reserved=7.1), unittest.mock.patch.object(torch.cuda, "empty_cache") as release, unittest.mock.patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=AssertionError("пик не сбрасывают: он нужен для сводки памяти")):
            self.assertTrue(trim_cache())
        release.assert_called_once_with()

    def test_keeps_cache_within_the_margin_and_without_cuda(self):
        import torch
        import unittest.mock

        with self.counters(peak=2.3, reserved=3.0), unittest.mock.patch.object(torch.cuda, "empty_cache", side_effect=AssertionError("запас в пределах 1 ГБ — кэш не трогают")):
            self.assertFalse(trim_cache())
        with self.counters(peak=5.0, reserved=6.5), unittest.mock.patch.object(torch.cuda, "empty_cache", side_effect=AssertionError("порог задан явно")):
            self.assertFalse(trim_cache(margin_gb=2.0))
        with unittest.mock.patch("torch.cuda.is_initialized", return_value=False):
            self.assertFalse(trim_cache())


def frame_matrix(size: int, rows: list[tuple[int, dict[int, float] | None]]) -> np.ndarray:
    """Кадры жадного вывода: ``(id токена с log-prob 0, прочие id → их log-prob)``; остальные токены — −9."""
    values = np.full((len(rows), size), -9.0, dtype=np.float32)
    for frame, (token, extra) in enumerate(rows):
        values[frame, token] = 0.0
        for other, log_prob in (extra or {}).items():
            values[frame, other] = log_prob
    return values


class AlignByTimeTest(unittest.TestCase):
    def test_monotone_pairs_with_skips(self):
        self.assertEqual(align_by_time([10, 30], [11, 29]), [(0, 0), (1, 1)])
        self.assertEqual(align_by_time([10, 30], [11]), [(0, 0), (1, None)])  # у второй гласной нет токена — пропущена
        self.assertEqual(align_by_time([10, 200], [195]), [(0, None), (1, 0)])  # дальняя гласная не стягивается через весь сигнал
        self.assertEqual(align_by_time([10, 20], [11, 19, 40]), [(0, 0), (1, 1), (None, 2)])  # лишний токен пропущен
        self.assertEqual(align_by_time([10, 20], [21]), [(0, None), (1, 0)])  # перекрёстные пары запрещены: порядок общий
        self.assertEqual(align_by_time([], [1, 2]), [(None, 0), (None, 1)])
        self.assertEqual(align_by_time([5], []), [(0, None)])
        self.assertEqual(align_by_time([], []), [])


PHONE_VOCAB = {0: "[PAD]", 1: "m", 2: "u", 3: stressed("u"), 4: "k", 5: "a", 6: stressed("a"), 7: "z", 8: "ɐ", 9: "o", 10: stressed("o")}


class TranscribeTest(unittest.TestCase):
    """Транскрипция с ударением на вручную заданных кадрах: «му́ка замок» от обеих голов."""

    class Vocab:
        extended_id_to_token = PHONE_VOCAB
        phone_blank = 0
        letter_blank = letter_blank_id()

    def letter_frames(self) -> np.ndarray:
        ids = {token: index for index, token in letter_vocab().items()}
        return frame_matrix(len(ids), [(ids[token], extra) for token, extra in (
            ("м", None), (stressed("у"), {ids["у"]: -1.8}), ("к", None), ("а", {ids[stressed("а")]: -3.0}), ("|", None),
            ("з", None), ("а", {ids[stressed("а")]: -2.6}), ("м", None), ("о", {ids[stressed("о")]: -2.4}), ("к", None),
        )])

    def assert_vowels(self, word, expected: list[tuple]) -> None:
        fields = ("letter", "letter_stressed", "letter_margin", "phone_token", "phone_stressed", "phone_margin")
        actual = [tuple(round(getattr(vowel, name), 5) if isinstance(getattr(vowel, name), float) else getattr(vowel, name) for name in fields) for vowel in word.vowels]
        self.assertEqual(actual, [tuple(row) for row in expected])

    def test_evidence_and_decisions_of_both_heads(self):
        phone = frame_matrix(11, [(1, None), (3, {2: -2.0}), (4, None), (5, {6: -2.5}), (0, None), (7, None), (8, None), (1, None), (9, {10: -3.0}), (4, None)])
        result = transcribe_stress(self.Vocab, phone, self.letter_frames())
        self.assertEqual(result.phones, ("m", stressed("u"), "k", "a", "z", "ɐ", "m", "o", "k"))
        self.assertEqual(result.text, "м" + stressed("у") + "ка замок")
        self.assertEqual([word.letters for word in result.words], ["мука", "замок"])
        soup, lock = result.words
        self.assert_vowels(soup, [("у", True, 1.8, "u", True, 2.0), ("а", False, -3.0, "a", False, -2.5)])
        self.assert_vowels(lock, [("а", False, -2.6, "ɐ", False, None), ("о", False, -2.4, "o", False, -3.0)])
        self.assertEqual((word_decision(soup, "phone", strict=True), word_decision(soup, "phone", strict=False)), (0, 0))
        self.assertEqual((word_decision(lock, "phone", strict=True), word_decision(lock, "phone", strict=False)), (None, 1))  # принудительно — гласная с наибольшим запасом, редуцированная без двойника не участвует
        self.assertEqual((word_decision(soup, "letter", strict=True), word_decision(soup, "letter", strict=False)), (0, 0))
        self.assertEqual((word_decision(lock, "letter", strict=True), word_decision(lock, "letter", strict=False)), (None, 1))
        # log-шансы ударного токена по сегментам гласных: уверенность двухгласного слова (положительная — первая гласная ударная)
        def odds(main: float, others: int) -> float:  # сегмент: ударный токен с log-prob main, прочие ударные — по −9
            probability = math.exp(main) + others * math.exp(-9.0)
            return math.log(probability) - math.log1p(-probability)

        letter_stressed = sum(is_stressed(token) for token in letter_vocab().values())
        self.assertAlmostEqual(soup.vowels[1].phone_acute, odds(-2.5, 2), places=5)
        # насыщенный сегмент («у́» с log-prob ровно 0) обрезается на ±27,63 c точностью вычитания ≈1e-4
        self.assertAlmostEqual(word_confidence(soup, "phone"), -math.log(1e-12) - odds(-2.5, 2), places=4)
        self.assertAlmostEqual(word_confidence(soup, "letter"), -math.log(1e-12) - odds(-3.0, letter_stressed - 1), places=4)
        self.assertLess(word_confidence(lock, "phone"), 0.0)  # ни одна гласная не ударная: шанс ударного токена выше у второй

    def test_word_confidence_needs_two_vowels_with_tokens_and_stressed_vocab(self):
        # телефонная голова пропустила «у»: для телефонной головы уверенности нет, буквенная судит
        phone = frame_matrix(11, [(1, None), (0, None), (4, None), (5, {6: -2.5}), (0, None), (7, None), (8, None), (1, None), (9, {10: -3.0}), (4, None)])
        soup = transcribe_stress(self.Vocab, phone, self.letter_frames()).words[0]
        self.assertIsNone(word_confidence(soup, "phone"))
        self.assertGreater(word_confidence(soup, "letter"), 0.0)

        class BaseVocab:  # базовая модель: в словаре нет ударных токенов
            extended_id_to_token = {0: "[PAD]", 1: "m", 2: "u", 4: "k", 5: "a", 7: "z", 8: "ɐ", 9: "o"}
            phone_blank = 0
            letter_blank = letter_blank_id()

        plain = frame_matrix(11, [(1, None), (2, None), (4, None), (5, None), (0, None), (7, None), (8, None), (1, None), (9, None), (4, None)])
        soup = transcribe_stress(BaseVocab, plain, self.letter_frames()).words[0]
        self.assertEqual([vowel.phone_acute for vowel in soup.vowels], [None, None])
        self.assertIsNone(word_confidence(soup, "phone"))
        self.assertGreater(word_confidence(soup, "letter"), 0.0)
        with self.assertRaises(ValueError):
            word_confidence(soup, "text")

    def test_letter_vowel_without_a_phone_token_has_no_phone_evidence(self):
        # телефонная голова пропустила «у»: «а» остаётся на своём кадре, а не подтягивается на её место
        phone = frame_matrix(11, [(1, None), (0, None), (4, None), (5, {6: -2.5}), (0, None), (7, None), (8, None), (1, None), (9, {10: -3.0}), (4, None)])
        soup = transcribe_stress(self.Vocab, phone, self.letter_frames()).words[0]
        self.assert_vowels(soup, [("у", True, 1.8, None, None, None), ("а", False, -3.0, "a", False, -2.5)])
        self.assertIsNone(word_decision(soup, "phone", strict=True))
        self.assertEqual(word_decision(soup, "phone", strict=False), 1)  # судит только по выровненным гласным
        self.assertEqual(word_decision(soup, "letter", strict=True), 0)

    def test_monosyllables_and_empty_letter_output_are_not_words(self):
        letters = self.letter_frames()[:5]  # только «му́ка» и граница
        result = transcribe_stress(self.Vocab, frame_matrix(11, [(1, None), (3, {2: -2.0})]), letters)
        self.assertEqual(result.phones, ("m", stressed("u")))
        self.assertEqual(result.text, "м" + stressed("у") + "ка")
        self.assertEqual([(vowel.letter, vowel.phone_token) for vowel in result.words[0].vowels], [("у", "u"), ("а", None)])  # у «а» нет токена в своих кадрах
        silent = np.full((7, len(letter_vocab())), -9.0, dtype=np.float32)
        silent[:, self.Vocab.letter_blank] = 0.0
        empty = transcribe_stress(self.Vocab, frame_matrix(11, [(0, None)] * 3), silent)
        self.assertEqual((empty.phones, empty.text, empty.words), ((), "", ()))

    def test_tiny_multitask_model_transcribes_waves(self):
        import tempfile
        from stress_audio_qa import model_ext
        from tiny_model import tiny_base, wave

        with tempfile.TemporaryDirectory() as tmp:
            model = model_ext.build_multitask(tiny_base(Path(tmp)), device="cpu")
            waves = [wave(4000, 1), wave(6000, 2)]
            phone, letter = batch_head_log_probs(model, waves)
            frames = model.frame_lengths([len(item) for item in waves]).tolist()
            self.assertEqual([lp.shape[0] for lp in phone], frames)  # только свои кадры
            self.assertEqual([lp.shape[1] for lp in phone], [len(model.extended_id_to_token)] * 2)
            self.assertEqual([lp.shape[1] for lp in letter], [len(letter_vocab())] * 2)
            for lp in phone + letter:
                np.testing.assert_allclose(np.exp(lp).sum(axis=1), np.ones(lp.shape[0]), rtol=1e-4)
            np.testing.assert_allclose(letter[1], batch_head_log_probs(model, [waves[1]])[1][0], rtol=1e-4, atol=1e-5)  # как одиночный прогон
            allowed_text = set(RUSSIAN_LETTERS + " " + ACUTE)  # знак ударения — отдельный символ в строке
            for result in transcribe_waves(model, waves):
                self.assertTrue(set(result.phones) <= set(model.extended_id_to_token.values()) - {"[PAD]"})
                self.assertTrue(set(result.text) <= allowed_text, result.text)
                # разбираются все многосложные слова текста и только они; буквы слова — без знаков ударения
                multi = [token for token in result.text.split() if sum(char in VOWELS for char in token) >= 2]
                self.assertEqual([word.letters for word in result.words], [token.replace(ACUTE, "") for token in multi])
                for word, token in zip(result.words, multi):
                    self.assertEqual("".join(vowel.letter for vowel in word.vowels), "".join(char for char in word.letters if char in VOWELS))
                    self.assertEqual([vowel.letter_stressed for vowel in word.vowels], [stressed(vowel.letter) in token for vowel in word.vowels])
                    for head in ("phone", "letter"):
                        decision = word_decision(word, head)
                        self.assertTrue(decision is None or 0 <= decision < len(word.vowels))


if __name__ == "__main__":
    unittest.main()
