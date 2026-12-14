"""Объявленность зависимостей: каждый сторонний импорт рантайма ставится файлами требований.

Импорты внутри функций считаются тоже: модуль лёгкого QA берёт ``torchaudio``
из тела функции, тесты это тело подменяют, и на чистой установке сервис падал
при старте с ``ModuleNotFoundError`` при зелёном наборе тестов.
"""

from __future__ import annotations

import ast
import functools
import importlib.metadata as metadata
import re
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIRS = ("stress_audio_qa", "tools")
VARIANTS = ("requirements-cpu.txt", "requirements-gpu.txt")
REQUIREMENT_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def runtime_imports() -> set[str]:
    """Имена импорта верхнего уровня в рантайме, кроме стандартной библиотеки и своих модулей."""
    own = {Path(name).parts[0] for name in RUNTIME_DIRS}
    own.update(path.stem for path in (PROJECT_ROOT / "tools").glob("*.py"))
    names: set[str] = set()
    for directory in RUNTIME_DIRS:
        for path in sorted((PROJECT_ROOT / directory).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
                if isinstance(node, ast.Import):
                    names.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names.add(node.module.split(".")[0])
    return names - own - sys.stdlib_module_names


def declared_packages(requirements: Path) -> set[str]:
    """Имена пакетов, которые ставит файл требований, с учётом вложенных ``-r``."""
    packages: set[str] = set()
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            packages |= declared_packages(requirements.parent / line[3:].strip())
        elif not line.startswith("-"):
            match = REQUIREMENT_NAME.match(line)
            assert match, f"не разобрать строку требований: {line}"
            packages.add(normalize(match.group(1)))
    return packages


@functools.lru_cache(maxsize=None)
def _module_map() -> dict[str, list[str]]:
    return metadata.packages_distributions()


def distributions(module: str) -> set[str]:
    """Имена дистрибутивов, предоставляющих модуль; для неустановленного — само имя."""
    known = _module_map().get(module)
    return {normalize(name) for name in known} if known else {normalize(module)}


class RequirementsTests(unittest.TestCase):
    def test_runtime_imports_are_declared_in_each_variant(self) -> None:
        imports = runtime_imports()
        missing = {}
        for variant in VARIANTS:
            declared = declared_packages(PROJECT_ROOT / variant)
            missing[variant] = sorted(
                f"{module} (дистрибутив: {', '.join(sorted(distributions(module)))})"
                for module in imports
                if not distributions(module) & declared
            )
        self.assertEqual(
            {variant: names for variant, names in missing.items() if names},
            {},
            "сторонние импорты рантайма, не названные в файлах требований",
        )

    def test_variants_declare_the_same_packages(self) -> None:
        declared = [declared_packages(PROJECT_ROOT / variant) for variant in VARIANTS]
        self.assertEqual(*declared, f"наборы пакетов {VARIANTS[0]} и {VARIANTS[1]} различаются")


if __name__ == "__main__":
    unittest.main()
