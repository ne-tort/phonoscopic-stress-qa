"""Поточная выборка из словаря RUAccent: читает записи из gzip-JSON с буфером и совпадает с полной загрузкой."""

import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.ruaccent import AccentEntry, RuAccent, entries  # noqa: E402


class SubsetTests(unittest.TestCase):
    def make(self, root: Path, indent: int | None) -> None:
        accents = {"замок": "зам+ок", "говорил": "говор+ил", "ежик": "+ежик", "слова": "сл+ова"}
        omographs = {"замок": ["з+амок", "зам+ок"], "вести": ["в+ести", "вест+и"]}
        yo_words = {"ежик": "+ёжик", "ешка": "+ёшка"}
        (root / "accents.json.gz").write_bytes(gzip.compress(json.dumps(accents, ensure_ascii=False, indent=indent).encode("utf-8")))
        (root / "omographs.json.gz").write_bytes(gzip.compress(json.dumps(omographs, ensure_ascii=False, indent=indent).encode("utf-8")))
        (root / "yo_words.json").write_text(json.dumps(yo_words, ensure_ascii=False), encoding="utf-8")

    def check(self, root: Path) -> None:
        full = RuAccent.load(root)
        part = RuAccent.subset(root, ["говорил", "вести", "ешка", "нет-такого-слова"])
        self.assertEqual(part.lookup("говорил"), full.lookup("говорил"))
        self.assertEqual(part.lookup("вести"), full.lookup("вести"))
        self.assertEqual(part.lookup("ешка"), full.lookup("ешка"))
        self.assertIsNone(part.lookup("замок"))
        self.assertEqual((part.stats["accents"], part.stats["omographs"], part.stats["yo_words"]), (1, 1, 1))

    def test_pretty_printed_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make(root, indent=1)
            self.check(root)

    def test_compact_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make(root, indent=None)
            self.check(root)

    def test_boundaries_inside_tokens(self) -> None:
        text = '{"замок": ["за+мок", "замо+к"], "вести": "вести+", "число": 12, "пусто": []}'
        expected = list(json.loads(text).items())
        for chunk in (1, 2, 3, 5, 7, 13, 4096):
            with self.subTest(chunk=chunk):
                self.assertEqual(list(entries(io.StringIO(text), chunk)), expected)

    def test_streaming_table_matches_full_load_and_skips_bad_rows(self) -> None:
        accents = {"говорил": "говор+ил", "как-то": "к+ак-т+о", "брак": "не+то-слово", "число": 7, "хвост": "хвост+"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "accents.json").write_text(json.dumps(accents, ensure_ascii=False), encoding="utf-8")
            (root / "omographs.json").write_text("{}", encoding="utf-8")
            (root / "yo_words.json").write_text("{}", encoding="utf-8")
            full = RuAccent.load(root)
            self.assertEqual(list(RuAccent.iter_accents(root)), [("говорил", (2,)), ("как-то", (0, 1))])  # говори́л: третья гласная
            self.assertEqual((full.lookup("говорил"), full.lookup("как-то")), (AccentEntry((2,), False), AccentEntry((0, 1), False)))
            self.assertEqual((full.lookup("брак"), full.lookup("число"), full.lookup("хвост")), (None, None, None))
            (root / "accents.json").unlink()
            with self.assertRaises(FileNotFoundError):
                list(RuAccent.iter_accents(root))

if __name__ == "__main__":
    unittest.main()
