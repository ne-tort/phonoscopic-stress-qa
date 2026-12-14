"""Тесты ``scripts/download-model.py``: скачивание из ``file://``, проверка
манифеста, идемпотентность и безопасная распаковка. Сеть не нужна."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPEC = importlib.util.spec_from_file_location(
    "download_model", PROJECT_ROOT / "scripts" / "download-model.py"
)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_bytes(files: dict[str, bytes]) -> bytes:
    manifest = {
        "schema": "qa-artifacts/1",
        "model": "m10-ft-token",
        "files": [
            {"path": name, "role": "test", "bytes": len(data), "sha256": sha256(data)}
            for name, data in sorted(files.items())
        ],
    }
    return (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_archive(path: Path, files: dict[str, bytes], *, extra_members=()) -> str:
    """Собрать tar.gz с каталогом ``m10-ft-token/``; вернуть SHA256 архива."""
    entries = dict(files)
    entries.setdefault("manifest.json", manifest_bytes(files))
    with tarfile.open(path, "w:gz") as tar:
        for name in sorted(entries):
            info = tarfile.TarInfo(f"m10-ft-token/{name}")
            info.size = len(entries[name])
            tar.addfile(info, io.BytesIO(entries[name]))
        for info, data in extra_members:
            if data is not None:
                info.size = len(data)
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return sha256(path.read_bytes())


class DownloadModelTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        self.dest = self.models / "m10-ft-token"
        self.archive = self.root / "m10-ft-token.tar.gz"
        self.files = {
            "best.pt": b"weights\x00\x01" * 1000,
            "config.yaml": b"model:\n  name: m10\n",
            "pronunciation-lexicon.jsonl": '{"word":"мир"}\n'.encode("utf-8"),
            "teacher/vocab.json": b'{"<blank>": 90}\n',
            "teacher/added_tokens.json": b"{}\n",
        }
        self.sha = write_archive(self.archive, self.files)

    def run_main(self, *arguments: str, expect_failure: bool = False) -> str:
        """Вернуть stdout и stderr; при ожидаемой ошибке — вместе с текстом SystemExit."""
        output = io.StringIO()
        errors = io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            if expect_failure:
                with self.assertRaises(SystemExit) as raised:
                    download.main(list(arguments), models=self.models)
                self.assertNotEqual(raised.exception.code, 0)
                text = str(raised.exception)
            else:
                code = download.main(list(arguments), models=self.models)
                self.assertEqual(code, 0)
                text = ""
        return output.getvalue() + errors.getvalue() + text

    def m10(self, *extra: str, url: str | None = None, sha: str | None = None,
            expect_failure: bool = False) -> str:
        arguments = [
            "--model", "m10",
            "--m10-url", url or self.archive.as_uri(),
            "--m10-sha256", sha or self.sha,
            *extra,
        ]
        return self.run_main(*arguments, expect_failure=expect_failure)

    def assert_extracted(self) -> None:
        for name, data in self.files.items():
            self.assertEqual((self.dest / name).read_bytes(), data, name)
        self.assertTrue((self.dest / "manifest.json").is_file())
        self.assertEqual([p.name for p in self.models.iterdir()], ["m10-ft-token"],
                         "архив и временные каталоги не должны оставаться")

    # --- штатный путь

    def test_run_downloads_extracts_verifies_and_removes_archive(self):
        output = self.m10()
        self.assert_extracted()
        self.assertIn("Скачивание", output)
        self.assertIn("проверен", output)

    def test_second_run_downloads_nothing(self):
        self.m10()
        missing = self.root / "missing.tar.gz"
        output = self.m10(url=missing.as_uri(), sha="00" * 32)
        self.assertIn("Уже распаковано", output)
        self.assertNotIn("Скачивание", output)
        self.assert_extracted()

    def test_other_files_in_destination_survive(self):
        self.dest.mkdir(parents=True)
        readme = self.dest / "README.md"
        readme.write_text("# модель\n", encoding="utf-8")
        self.m10()
        self.m10("--force")
        self.assertEqual(readme.read_text(encoding="utf-8"), "# модель\n")
        self.assert_extracted()

    def test_force_downloads_again(self):
        self.m10()
        output = self.m10("--force")
        self.assertIn("Скачивание", output)
        self.assert_extracted()

    def test_damaged_file_downloads_again(self):
        self.m10()
        (self.dest / "best.pt").write_bytes(b"broken")
        output = self.m10()
        self.assertIn("Скачивание", output)
        self.assert_extracted()

    def test_missing_manifest_file_downloads_again(self):
        self.m10()
        (self.dest / "teacher" / "vocab.json").unlink()
        self.m10()
        self.assert_extracted()

    # --- повреждённая загрузка

    def test_wrong_archive_hash_is_rejected(self):
        output = self.m10(sha="00" * 32, expect_failure=True)
        self.assertIn("SHA256 не совпал", output)
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(self.models.iterdir()), [])

    def test_incomplete_download_is_not_kept(self):
        """Ответ короче Content-Length не должен оставлять файл на месте."""

        class ShortResponse(io.BytesIO):
            headers = {"Content-Length": str(self.archive.stat().st_size + 1000)}

            def __enter__(self):
                return self

            def __exit__(self, *arguments):
                self.close()

        payload = ShortResponse(self.archive.read_bytes())
        with mock.patch.object(download.urllib.request, "urlopen", return_value=payload):
            output = self.run_main(
                "--model", "m10", "--m10-url", "https://example.invalid/model.tar.gz",
                "--m10-sha256", self.sha, expect_failure=True,
            )
        self.assertIn("Размер не совпал", output)
        self.assertEqual(list(self.models.iterdir()), [])

    # --- недоверенный архив

    def test_path_traversal_is_rejected(self):
        evil = tarfile.TarInfo("m10-ft-token/../../evil.txt")
        sha = write_archive(self.archive, self.files, extra_members=[(evil, b"pwned")])
        output = self.m10(sha=sha, expect_failure=True)
        self.assertIn("Небезопасный путь", output)
        self.assertFalse((self.root / "evil.txt").exists())
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(self.models.iterdir()), [])

    def test_absolute_path_is_rejected(self):
        evil = tarfile.TarInfo("/etc/passwd-evil")
        sha = write_archive(self.archive, self.files, extra_members=[(evil, b"pwned")])
        output = self.m10(sha=sha, expect_failure=True)
        self.assertIn("Небезопасный путь", output)
        self.assertFalse(self.dest.exists())

    def test_symlink_member_is_rejected(self):
        link = tarfile.TarInfo("m10-ft-token/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        sha = write_archive(self.archive, self.files, extra_members=[(link, None)])
        output = self.m10(sha=sha, expect_failure=True)
        self.assertIn("Неподдерживаемый элемент", output)
        self.assertFalse((self.dest / "link").is_symlink())
        self.assertFalse(self.dest.exists())

    def test_archive_without_model_directory_is_rejected(self):
        other = self.root / "other.tar.gz"
        with tarfile.open(other, "w:gz") as tar:
            info = tarfile.TarInfo("elsewhere/manifest.json")
            payload = manifest_bytes({})
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        sha = sha256(other.read_bytes())
        output = self.m10(url=other.as_uri(), sha=sha, expect_failure=True)
        self.assertIn("нет каталога m10-ft-token/", output)
        self.assertFalse(self.dest.exists())

    def test_manifest_mismatch_keeps_destination_intact(self):
        broken = dict(self.files)
        broken["manifest.json"] = manifest_bytes({**self.files, "best.pt": b"another-weights"})
        sha = write_archive(self.archive, broken)
        self.dest.mkdir(parents=True)
        readme = self.dest / "README.md"
        readme.write_text("# модель\n", encoding="utf-8")
        output = self.m10(sha=sha, expect_failure=True)
        self.assertIn("проверку манифеста", output)
        self.assertIn("best.pt", output)
        self.assertEqual([p.name for p in self.dest.iterdir()], ["README.md"])
        self.assertEqual([p.name for p in self.models.iterdir()], ["m10-ft-token"],
                         "временный каталог не должен оставаться")

    def test_empty_manifest_is_rejected(self):
        broken = dict(self.files)
        broken["manifest.json"] = manifest_bytes({})
        sha = write_archive(self.archive, broken)
        output = self.m10(sha=sha, expect_failure=True)
        self.assertIn("проверку манифеста", output)
        self.assertFalse(self.dest.exists())

    # --- полная модель

    def test_v3_download_uses_models_dir(self):
        weights = b"v3-weights" * 1000
        source = self.root / "model.safetensors"
        source.write_bytes(weights)
        with mock.patch.object(download, "V3_SHA256", sha256(weights)):
            output = self.run_main("--model", "v3", "--v3-url", source.as_uri())
            again = self.run_main("--model", "v3", "--v3-url", source.as_uri())
        target = self.models / "phonoscopic-stress-v3" / "model.safetensors"
        self.assertEqual(target.read_bytes(), weights)
        self.assertIn("Скачивание", output)
        self.assertIn("Уже скачано", again)
        self.assertEqual([p.name for p in self.models.iterdir()], ["phonoscopic-stress-v3"])

    def test_damaged_v3_weights_download_again(self):
        weights = b"v3-weights" * 1000
        source = self.root / "model.safetensors"
        source.write_bytes(weights)
        with mock.patch.object(download, "V3_SHA256", sha256(weights)):
            self.run_main("--model", "v3", "--v3-url", source.as_uri())
            target = self.models / "phonoscopic-stress-v3" / "model.safetensors"
            target.write_bytes(b"broken")
            output = self.run_main("--model", "v3", "--v3-url", source.as_uri())
        self.assertEqual(target.read_bytes(), weights)
        self.assertIn("перекачиваю", output)
        self.assertFalse(target.with_name("model.safetensors.part").exists())


if __name__ == "__main__":
    unittest.main()
