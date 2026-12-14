from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.store import SAMPLE_RATE, StoreReader, StoreWriter, pcm16, Utterance  # noqa: E402


def utterance(index: int, offset: int, length: int) -> Utterance:
    return Utterance(
        id=f"test-{index:03d}",
        corpus="test",
        group=f"g{index % 2}",
        offset=offset,
        length=length,
        text=f"текст {index}",
        meta={"source": "unit"},
    )


class StoreTest(unittest.TestCase):
    def test_write_read_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = StoreWriter(tmp, corpus="test")
            samples = [np.array([-32768, -1, 0, 1, 32767], dtype=np.int16), np.zeros(3, dtype=np.int16)]
            offset = 0
            for index, chunk in enumerate(samples):
                writer.append(utterance(index, offset, len(chunk)), chunk)
                offset += len(chunk)
            writer.close()

            with StoreReader(tmp, corpus="test") as reader:
                self.assertEqual(len(reader), 2)
                self.assertEqual(reader.sample_rate, SAMPLE_RATE)
                self.assertEqual(reader.corpus, "test")
                np.testing.assert_array_equal(reader.read(reader.utterances[0]), samples[0].astype(np.float32) / 32768.0)
                np.testing.assert_array_equal(reader.read(reader.utterances[1]), np.zeros(3, dtype=np.float32))
                self.assertEqual(reader.utterances[1].text, "текст 1")
                self.assertEqual(reader.utterances[1].group, "g1")
                self.assertEqual(reader.utterances[1].meta, {"source": "unit"})
            # Каталог корпуса можно открыть и напрямую, и по единственному вложенному корпусу.
            self.assertEqual({path.name for path in Path(tmp, "test").iterdir()}, {"audio.int16", "manifest.jsonl", "meta.json"})
            with StoreReader(Path(tmp) / "test") as reader:
                self.assertEqual(len(reader), 2)
            with StoreReader(tmp) as reader:
                self.assertEqual(reader.corpus, "test")

    def test_resume_skips_written_and_truncates_torn_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = StoreWriter(tmp, corpus="test")
            writer.append(utterance(0, 0, 4), np.array([1, 2, 3, 4], dtype=np.int16))
            writer.close()
            # Имитируем обрыв: в аудио остался «хвост» без строки манифеста.
            with open(Path(tmp) / "test" / "audio.int16", "ab") as handle:
                handle.write(b"\x01\x00" * 7)

            writer = StoreWriter(tmp, corpus="test")
            self.assertEqual(writer.resumed, 1)
            writer.append(utterance(1, 4, 2), np.array([5, 6], dtype=np.int16))
            writer.close()
            with StoreReader(tmp, corpus="test") as reader:
                self.assertEqual(len(reader), 2)
                self.assertEqual(reader.audio_length, 6)
                np.testing.assert_array_equal(reader.read(reader.utterances[1]), np.array([5 / 32768, 6 / 32768], dtype=np.float32))

    def test_ambiguous_root_requires_corpus_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                StoreReader(tmp)
            for name in ("one", "two"):
                StoreWriter(tmp, corpus=name).close()
            with self.assertRaises(ValueError):
                StoreReader(tmp)
            with StoreReader(tmp, corpus="two") as reader:
                self.assertEqual(reader.corpus, "two")
                self.assertEqual(reader.directory, Path(tmp) / "two")
            # Два корпуса не мешают друг другу: общий корень, разные файлы.
            self.assertTrue((Path(tmp) / "one" / "audio.int16").is_file())
            self.assertTrue((Path(tmp) / "two" / "audio.int16").is_file())

    def test_invalid_corpus_name_and_foreign_directory_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("", "..", "a/b", "a\\b"):
                with self.assertRaises(ValueError):
                    StoreWriter(tmp, corpus=name)
            StoreWriter(tmp, corpus="test").close()
            # В каталог с чужим meta.json (например, после ручного переименования) писать нельзя.
            (Path(tmp) / "other").mkdir()
            (Path(tmp) / "other" / "meta.json").write_text(json.dumps({"corpus": "test", "sample_rate": SAMPLE_RATE, "dtype": "int16"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                StoreWriter(tmp, corpus="other")

    def test_duplicate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = StoreWriter(tmp, corpus="test")
            writer.append(utterance(0, 0, 1), np.array([1], dtype=np.int16))
            with self.assertRaises(ValueError):
                writer.append(utterance(0, 1, 1), np.array([1], dtype=np.int16))
            writer.close()

    def test_wrong_offset_or_length_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = StoreWriter(tmp, corpus="test")
            with self.assertRaises(ValueError):
                writer.append(utterance(0, 3, 1), np.array([1], dtype=np.int16))
            with self.assertRaises(ValueError):
                writer.append(utterance(0, 0, 2), np.array([1], dtype=np.int16))
            writer.close()

    def test_pcm16_clips_and_rounds(self):
        np.testing.assert_array_equal(pcm16(np.array([0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -3.0], dtype=np.float32)),
                                      np.array([0, 16384, -16384, 32767, -32768, 32767, -32768], dtype=np.int16))
        with self.assertRaises(ValueError):
            pcm16(np.array([np.nan], dtype=np.float32))

    def test_reader_requires_matching_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            StoreWriter(tmp, corpus="test").close()
            with self.assertRaises(ValueError):
                StoreReader(tmp, corpus="other")
            with self.assertRaises(ValueError):
                StoreReader(Path(tmp) / "missing")

    def test_empty_store_is_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            StoreWriter(tmp, corpus="empty").close()
            with StoreReader(tmp) as reader:
                self.assertEqual(len(reader), 0)
                self.assertEqual(reader.audio_length, 0)


if __name__ == "__main__":
    unittest.main()
