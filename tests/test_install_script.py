"""``deploy/install.sh``: когда нужен интерпретатор ``--python`` и когда уже нет.

Скрипт запускается на копии во временном каталоге, без сети и без настоящих
зависимостей. Интерпретатор ``python3`` в ``PATH`` и интерпретатор ``.venv`` —
подделки (``fake_python.py``): они отвечают только на вызовы, которые делает
скрипт, и делают вид, что ставят зависимости и скачивают модели.

На хосте со старым системным ``python3`` (Ubuntu 22.04, Debian 12) интерпретатор
3.12 передают в ``--python`` при первой установке. Повторный запуск («Обновление»
в docs/deployment.md) ``--python`` не передаёт: venv уже есть, и требовать
интерпретатор для его создания — отказывать в обновлении на рабочей установке.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INSTALL_SH = PROJECT_ROOT / "deploy" / "install.sh"

# Поддельный интерпретатор. Версию задаёт FAKE_PYTHON_VERSION (например "3.10.12").
FAKE_PYTHON = '''\
import os
import pathlib
import shutil
import sys

version = tuple(int(part) for part in os.environ["FAKE_PYTHON_VERSION"].split(".")[:2])
args = sys.argv[1:]
if args == ["--version"]:
    print("Python " + os.environ["FAKE_PYTHON_VERSION"])
elif args[:1] == ["-c"]:  # install.sh через -c проверяет только версию интерпретатора
    sys.exit(0 if version >= (3, 12) else 1)
elif args[:2] == ["-m", "venv"]:
    bin_dir = pathlib.Path(args[2]) / "bin"
    bin_dir.mkdir(parents=True)
    shutil.copyfile(os.environ["FAKE_PYTHON_STUB"], bin_dir / "python")
    (bin_dir / "python").chmod(0o755)
sys.exit(0)
'''


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
    path.chmod(0o755)


@lru_cache(maxsize=None)
def shell() -> str:
    """Bash, в котором пути теста имеют смысл: на Windows это Git Bash (MSYS), а не WSL."""
    bash = shutil.which("bash")
    if bash is None:
        raise unittest.SkipTest("нужен bash: install.sh — сценарий для него")
    system = subprocess.run(
        [bash, "-c", "uname -s"], capture_output=True, text=True, encoding="utf-8", timeout=60
    ).stdout.strip()
    if os.name == "nt" and not system.startswith(("MSYS", "MINGW")):
        raise unittest.SkipTest(f"нужен bash с путями Windows (Git Bash), найден {system}")
    return bash


class InstallScriptTests(unittest.TestCase):
    def run_install(self, system_python: str, *, venv: bool) -> tuple[subprocess.CompletedProcess, bool]:
        """Возвращает результат запуска и создан ли ``.venv`` (или был с самого начала)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            (repo / "deploy").mkdir(parents=True)
            shutil.copyfile(INSTALL_SH, repo / "deploy" / "install.sh")
            fake_bin = root / "bin"
            fake_bin.mkdir()
            write_executable(
                fake_bin / "python3",
                f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" "{(root / "fake_python.py").as_posix()}" "$@"\n',
            )
            (root / "fake_python.py").write_text(FAKE_PYTHON, encoding="utf-8", newline="\n")
            venv_python = repo / ".venv" / "bin" / "python"
            if venv:
                venv_python.parent.mkdir(parents=True)
                write_executable(venv_python, (fake_bin / "python3").read_text(encoding="utf-8"))
            env = {
                **os.environ,
                "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
                "FAKE_PYTHON_VERSION": system_python,
                "FAKE_PYTHON_STUB": str(fake_bin / "python3"),
            }
            result = subprocess.run(
                [shell(), "repo/deploy/install.sh"],
                cwd=root,
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
            return result, venv_python.exists()

    def test_existing_venv_is_reused_without_a_suitable_system_python(self) -> None:
        result, _ = self.run_install("3.10.12", venv=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Создаю venv", result.stdout)

    def test_old_system_python_is_rejected_before_a_venv_is_created(self) -> None:
        result, venv_created = self.run_install("3.10.12", venv=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("3.12", result.stderr)
        self.assertFalse(venv_created, "отказ должен наступить до создания .venv")

    def test_first_run_creates_venv_with_the_given_interpreter(self) -> None:
        result, venv_created = self.run_install("3.12.6", venv=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Создаю venv", result.stdout)
        self.assertTrue(venv_created)


if __name__ == "__main__":
    unittest.main()
