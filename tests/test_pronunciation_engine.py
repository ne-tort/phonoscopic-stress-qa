"""Тесты фасада: пайплайн без реальной модели (подменённые компоненты)."""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import pronunciation  # noqa: E402
from stress_audio_qa.mobile.lexicon import Entry, PronunciationLexicon  # noqa: E402
from stress_audio_qa.pronunciation import engine as engine_module  # noqa: E402
from stress_audio_qa.pronunciation import PronunciationQa, QaOptions  # noqa: E402
from stress_audio_qa.pronunciation.options import ChunkedOptions  # noqa: E402
from stress_audio_qa.pronunciation.report import validate_report  # noqa: E402
from phone_fixtures import BLANK, VOCAB, path, posteriors  # noqa: E402

B, A = 0, 1


def fake_model() -> SimpleNamespace:
    """Подменённая модель: таблица позиций 4000 кадров × 20 мс = 80 с целиком.

    Новый объект на каждый вызов — тесты меняют ``max_frames`` и не должны
    влиять друг на друга.
    """
    return SimpleNamespace(encoder=SimpleNamespace(max_frames=4_000))

LEXICON = PronunciationLexicon([
    Entry(word="ба", stress=0, phones=("b", "a"), stressed=-1, count=1),
    Entry(word="баба", stress=0, phones=("b", "a", "b", "a"), stressed=-1, count=1),
])

CONFIG = SimpleNamespace(
    encoder=SimpleNamespace(subsampling=2),
    frontend=SimpleNamespace(
        sample_rate=16000, n_mels=80, n_fft=512,
        win_length=400, hop_length=160, f_min=0.0, f_max=8000.0,
    ),
)


@contextmanager
def fake_engine(logits: np.ndarray, stress_logits: np.ndarray, options: QaOptions | None = None):
    def infer(model, mel):
        return logits, stress_logits

    with patch.object(engine_module, "load_config", return_value=CONFIG), \
            patch.object(engine_module, "load_checkpoint", side_effect=lambda *args, **kwargs: fake_model()), \
            patch.object(engine_module.pronunciation_lexicon.PronunciationLexicon, "load", return_value=LEXICON), \
            patch.object(engine_module, "load_vocab", return_value=VOCAB), \
            patch.object(engine_module, "make_mel_transform", return_value=None), \
            patch.object(engine_module, "log_mel", return_value=np.zeros((len(logits), 80), dtype=np.float32)), \
            patch.object(engine_module, "infer_mel", side_effect=infer):
        yield PronunciationQa(options or QaOptions())


def fixture(tokens: list[int], *, stress: np.ndarray | None = None):
    _, logits = posteriors(path(tokens))
    stress_logits = np.full(len(logits), -4.0) if stress is None else stress
    return logits.astype(np.float32), stress_logits.astype(np.float32)


class FacadeTests(unittest.TestCase):
    def test_clean_wave(self) -> None:
        logits, stress = fixture([B, A])
        with fake_engine(logits, stress) as qa:
            analysis = qa.analyze_wave(np.zeros(1600, dtype=np.float32), "ба")
        report = analysis.report
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["status"], "ok")
        self.assertEqual(report["text"]["stressed"], "ба́")
        self.assertEqual(report["words"][0]["stressExpectedVowel"], 0)
        self.assertEqual(report["freePhones"][0]["token"], "b")
        self.assertEqual(report["audio"]["decoded"], "memory")
        self.assertEqual(analysis.mobile["status"], "OK")
        self.assertEqual(analysis.warnings, [])
        self.assertEqual(report["streaming"], None)

    def test_tags_are_stripped(self) -> None:
        logits, stress = fixture([B, A])
        with fake_engine(logits, stress) as qa:
            analysis = qa.analyze_wave(np.zeros(1600, dtype=np.float32), "<b>ба</b> [angry]")
        report = analysis.report
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["text"]["cleaned"], "ба")
        self.assertEqual(report["text"]["ignoredTags"], ["<b>", "</b>", "[angry]"])
        self.assertIn("tags_stripped:3", report["warnings"])
        self.assertEqual(report["verdict"]["status"], "ok")

    def test_oov_word(self) -> None:
        logits, stress = fixture([B, A])
        with fake_engine(logits, stress, QaOptions(g2p_oov=False)) as qa:
            analysis = qa.analyze_wave(np.zeros(1600, dtype=np.float32), "корова")
        report = analysis.report
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["verdict"]["status"], "unknown")
        self.assertEqual(report["text"]["oovWords"], ["корова"])
        self.assertEqual(report["text"]["coverage"], 0.0)
        self.assertIn("oov_words:1", report["warnings"])
        self.assertEqual(report["warnings"].count("no_stress_mark:1"), 1)

    def test_oov_g2p_fallback(self) -> None:
        # «баб» нет в тестовом лексиконе, но rule-based G2P даёт b,a,p —
        # запись оценивается, а не уходит в UNKNOWN из-за одного слова.
        logits, stress = fixture([B, A, 2])
        with fake_engine(logits, stress) as qa:
            analysis = qa.analyze_wave(np.zeros(2400, dtype=np.float32), "баб")
        report = analysis.report
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["text"]["oovWords"], [])
        self.assertEqual(report["text"]["g2pWords"], ["баб"])
        self.assertEqual(report["text"]["coverage"], 1.0)
        self.assertEqual(report["words"][0]["source"], "g2p")
        self.assertEqual(report["counts"]["g2pWords"], 1)
        self.assertEqual(report["model"]["oovFallback"], "g2p")
        self.assertIn("g2p_fallback:1", report["warnings"])
        self.assertEqual(report["verdict"]["status"], "ok")

    def test_stress_override(self) -> None:
        stress = np.full(len(path([B, A, B, A])), -4.0)
        stress[10:12] = 4.0
        logits, _ = fixture([B, A, B, A], stress=stress)
        with fake_engine(logits, stress) as qa:
            analysis = qa.analyze_wave(np.zeros(1600, dtype=np.float32), "баба", stress=[1])
        report = analysis.report
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["text"]["stressed"], "баба́")
        self.assertEqual(report["words"][0]["stressExpectedVowel"], 1)
        self.assertEqual(report["words"][0]["stressObservedVowel"], 1)
        self.assertTrue(report["words"][0]["stressCorrect"])
        self.assertEqual(report["verdict"]["status"], "ok")
        self.assertIn("stress_overrides:1", report["warnings"])

    def test_wav_file(self) -> None:
        logits, stress = fixture([B, A])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "take.wav"
            samples = np.zeros(1600, dtype="<i2")
            with wave.open(str(target), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(samples.tobytes())
            with fake_engine(logits, stress) as qa:
                analysis = qa.analyze_file(target, "ба", item_id="take-1", meta={"voice": "x"})
        report = analysis.report
        self.assertEqual(validate_report(report), [])
        self.assertEqual(report["audio"]["decoded"], "wav")
        self.assertEqual(report["audio"]["path"], str(target))
        self.assertEqual(report["id"], "take-1")
        self.assertEqual(report["meta"], {"voice": "x"})
        self.assertGreaterEqual(report["performance"]["decodeMs"], 0.0)

    def test_many(self) -> None:
        logits, stress = fixture([B, A])
        audio = (
            np.zeros(1600, dtype=np.float32),
            {"path": "x.wav", "durationMs": 100.0, "sampleRate": 16000, "decoded": "wav"},
        )
        with fake_engine(logits, stress) as qa, \
                patch.object(engine_module, "load_audio", return_value=audio):
            results = list(qa.analyze_many([("a.wav", "ба"), {"id": "b", "audio": "b.wav", "text": "ба"}]))
        self.assertEqual([item.report["id"] for item in results], [None, "b"])
        self.assertEqual([item.status for item in results], ["ok", "ok"])

    def test_warmup_and_raw(self) -> None:
        logits, stress = fixture([B, A])
        with fake_engine(logits, stress) as qa:
            self.assertGreaterEqual(qa.warmup(), 0.0)
            with patch.object(engine_module, "QaOptions", QaOptions):
                pass
        with fake_engine(logits, stress) as qa:
            qa.options = QaOptions(include_raw=True)
            analysis = qa.analyze_wave(np.zeros(1600, dtype=np.float32), "ба")
            with tempfile.TemporaryDirectory() as directory:
                target = analysis.raw_npz(Path(directory) / "raw.npz")
                self.assertTrue(target.exists())
                with np.load(target) as data:
                    self.assertEqual(set(data.files), {"mel", "logits", "stressLogits"})


class AudioLimitTests(unittest.TestCase):
    """Целиком модель принимает не больше таблицы позиций: предел известен заранее."""

    def test_limit_follows_position_table(self) -> None:
        with fake_engine(*fixture([B, A])) as qa:
            self.assertEqual(qa.max_audio_seconds, 80.0)

    def test_longer_wave_is_typed_error_before_model_run(self) -> None:
        logits, stress = fixture([B, A])
        with fake_engine(logits, stress) as qa:
            qa.model.encoder.max_frames = 3  # 3 кадра × 20 мс = 60 мс
            with self.assertRaises(engine_module.AudioTooLongError) as caught:
                qa.analyze_wave(np.zeros(16000, dtype=np.float32), "ба")
            self.assertEqual(engine_module.infer_mel.call_count, 0)
        self.assertIsInstance(caught.exception, ValueError)
        # Тип доступен из публичного фасада: клиент ловит его, не заглядывая во внутренние модули.
        self.assertIs(type(caught.exception), pronunciation.AudioTooLongError)
        self.assertIn("1.0 с", str(caught.exception))
        self.assertIn("0.06 с", str(caught.exception))

    def test_wave_at_limit_is_analyzed(self) -> None:
        logits, stress = fixture([B, A])
        with fake_engine(logits, stress) as qa:
            qa.model.encoder.max_frames = 3  # 60 мс
            analysis = qa.analyze_wave(np.zeros(960, dtype=np.float32), "ба")
            self.assertEqual(engine_module.infer_mel.call_count, 1)
        self.assertEqual(analysis.report["verdict"]["status"], "ok")

    def test_longer_file_is_typed_error(self) -> None:
        logits, stress = fixture([B, A])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "long.wav"
            with wave.open(str(target), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(np.zeros(16000, dtype="<i2").tobytes())
            with fake_engine(logits, stress) as qa:
                qa.model.encoder.max_frames = 3
                with self.assertRaises(engine_module.AudioTooLongError):
                    qa.analyze_file(target, "ба")

    def test_chunked_mode_has_no_whole_file_limit(self) -> None:
        with fake_engine(*fixture([B, A]), QaOptions(chunked=ChunkedOptions())) as qa:
            self.assertIsNone(qa.max_audio_seconds)


if __name__ == "__main__":
    unittest.main()
