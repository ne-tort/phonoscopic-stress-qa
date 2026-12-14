"""Тесты ``tools/pack_qa_artifacts.py``: архив компактной модели повторяет layout
релиза, текстовые файлы в нём — LF, сборка воспроизводима, ``download-model.py``
его принимает."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import tarfile
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pack = load("pack_qa_artifacts", "tools/pack_qa_artifacts.py")
download = load("download_model", "scripts/download-model.py")

MODEL = "m10-ft-token"
MEMBERS = [
    MODEL,
    f"{MODEL}/teacher",
    f"{MODEL}/best.pt",
    f"{MODEL}/config.yaml",
    f"{MODEL}/pronunciation-lexicon.jsonl",
    f"{MODEL}/teacher/added_tokens.json",
    f"{MODEL}/teacher/vocab.json",
    f"{MODEL}/manifest.json",
]
ROLES = {
    "best.pt": "checkpoint",
    "config.yaml": "config",
    "pronunciation-lexicon.jsonl": "lexicon",
    "teacher/vocab.json": "teacher",
    "teacher/added_tokens.json": "teacher",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PackArtifactsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Текстовые входы намеренно с CRLF: как после checkout на Windows.
        self.checkpoint = self.write("ckpt/best.pt", b"\x00\x01\r\nweights" * 1000)
        self.config = self.write("models/config.yaml", b"model:\r\n  name: m10\r\n")
        self.lexicon = self.write("ckpt/pronunciation-lexicon.jsonl",
                                  '{"word":"мир"}\r\n'.encode("utf-8"))
        self.teacher = self.root / "ckpt" / "teacher"
        self.write("ckpt/teacher/vocab.json", b'{"<blank>": 90}\r\n')
        self.write("ckpt/teacher/added_tokens.json", b"{}\r\n")
        self.output = self.root / "artifacts" / f"{MODEL}.tar.gz"
        self.models = self.root / "models-dir"

    def write(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def pack(self, output: Path | None = None, *, force: bool = False) -> dict:
        return pack.build(self.checkpoint, self.config, self.lexicon, self.teacher,
                          output or self.output, force=force)

    def members(self, path: Path | None = None) -> dict[str, tarfile.TarInfo]:
        with tarfile.open(path or self.output, "r:gz") as tar:
            return {member.name: member for member in tar.getmembers()}

    def test_layout_matches_release(self):
        self.pack()
        self.assertEqual(list(self.members()), MEMBERS)

    def test_text_files_are_lf_and_manifest_matches(self):
        manifest = self.pack()
        self.assertEqual({item["path"]: item["role"] for item in manifest["files"]}, ROLES)
        with tarfile.open(self.output, "r:gz") as tar:
            for item in manifest["files"]:
                data = tar.extractfile(f"{MODEL}/{item['path']}").read()
                self.assertEqual(sha256(data), item["sha256"], item["path"])
                self.assertEqual(len(data), item["bytes"], item["path"])
                if not item["path"].endswith(".pt"):
                    self.assertNotIn(b"\r", data, item["path"])
            stored = tar.extractfile(f"{MODEL}/manifest.json").read()
        self.assertEqual(json.loads(stored), manifest)
        self.assertNotIn(b"\r", stored)
        self.assertEqual(stored.decode("utf-8"), json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        self.assertEqual((manifest["schema"], manifest["model"]), ("qa-artifacts/1", MODEL))

    def test_checkpoint_bytes_are_untouched(self):
        manifest = self.pack()
        with tarfile.open(self.output, "r:gz") as tar:
            data = tar.extractfile(f"{MODEL}/best.pt").read()
        self.assertEqual(data, self.checkpoint.read_bytes())
        self.assertEqual(sha256(data), manifest["files"][0]["sha256"])

    def test_tar_metadata_is_normalized(self):
        self.pack()
        members = self.members()
        self.assertEqual([name for name, member in members.items() if member.isdir()],
                         [MODEL, f"{MODEL}/teacher"])
        self.assertTrue(all(member.isfile() for name, member in members.items() if not member.isdir()))
        for name, member in members.items():
            with self.subTest(name):
                self.assertEqual((member.uid, member.gid, member.uname, member.gname), (0, 0, "", ""))
                self.assertEqual(member.mtime, 0)
                self.assertEqual(member.mode, 0o755 if member.isdir() else 0o644)

    def test_build_is_reproducible(self):
        self.pack()
        first = sha256(self.output.read_bytes())
        time.sleep(1.1)
        again = self.root / "again" / f"{MODEL}.tar.gz"
        self.pack(again)
        self.assertEqual(sha256(again.read_bytes()), first)
        # То же содержимое по другому пути и с другим временем входов — тот же архив.
        later = time.time() + 3600
        for path in (self.checkpoint, self.config, self.lexicon):
            os.utime(path, (later, later))
        third = self.root / "third.tar.gz"
        self.pack(third)
        self.assertEqual(sha256(third.read_bytes()), first)

    def test_source_date_epoch_sets_mtime(self):
        with mock.patch.dict(os.environ, {"SOURCE_DATE_EPOCH": "1797000000"}):
            self.pack()
        self.assertTrue(all(member.mtime == 1797000000 for member in self.members().values()))

    def test_existing_output_requires_force(self):
        self.pack()
        first = sha256(self.output.read_bytes())
        with self.assertRaises(SystemExit):
            self.pack()
        self.assertEqual(sha256(self.output.read_bytes()), first)
        self.pack(force=True)
        self.assertEqual(sha256(self.output.read_bytes()), first)
        self.assertEqual([p.name for p in self.output.parent.iterdir()], [f"{MODEL}.tar.gz"])

    def test_missing_inputs_are_reported(self):
        with self.assertRaises(SystemExit) as raised:
            pack.build(self.root / "no-best.pt", self.config, self.root / "no-lexicon.jsonl",
                       self.teacher, self.output)
        message = str(raised.exception)
        self.assertIn("no-best.pt", message)
        self.assertIn("no-lexicon.jsonl", message)
        self.assertFalse(self.output.exists())

    def test_round_trip_with_downloader(self):
        manifest = self.pack()
        output = io.StringIO()
        with redirect_stdout(output):
            code = download.main(
                ["--model", "m10", "--m10-url", self.output.as_uri(),
                 "--m10-sha256", sha256(self.output.read_bytes())],
                models=self.models,
            )
        self.assertEqual(code, 0)
        for item in manifest["files"]:
            path = self.models / MODEL / item["path"]
            self.assertEqual(sha256(path.read_bytes()), item["sha256"], item["path"])
        self.assertIn("манифест проверен", output.getvalue())

    def test_cli_writes_archive_and_prints_hash(self):
        output = self.root / "cli.tar.gz"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = pack.main([
                "--checkpoint", str(self.checkpoint),
                "--lexicon", str(self.lexicon),
                "--config", str(self.config),
                "--teacher", str(self.teacher),
                "--output", str(output),
            ])
        self.assertEqual(code, 0)
        self.assertIn(sha256(output.read_bytes()), stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
