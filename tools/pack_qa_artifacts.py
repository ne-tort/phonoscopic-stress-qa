#!/usr/bin/env python3
"""Собрать релизный архив компактной модели ``m10-ft-token.tar.gz``.

В архив попадает только то, что читает ``PronunciationQa``: чекпойнт, конфиг,
лексикон и два файла словаря, плюс ``manifest.json`` с размерами и SHA256 — его
проверяет ``scripts/download-model.py``.

Сборка воспроизводима: текстовые артефакты записываются с LF, владелец и время
файлов в tar не зависят от машины сборки (время — ``SOURCE_DATE_EPOCH`` или 0),
gzip — без имени файла и метки времени. Одни и те же входы дают архив с тем же
SHA256 на любой платформе.

Входы (чекпойнт и лексикон) в репозиторий не входят — это результат обучения.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[1]
MODEL = "m10-ft-token"
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".yaml", ".yml"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_artifact(path: Path) -> bytes:
    """Прочитать артефакт; текстовый — с LF независимо от платформы сборки."""
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return data


def build(checkpoint: Path, config: Path, lexicon: Path, teacher: Path,
          output: Path, *, force: bool = False) -> dict:
    """Собрать ``output`` (tar.gz) и вернуть манифест."""
    sources: dict[str, tuple[Path, str]] = {
        "best.pt": (checkpoint, "checkpoint"),
        "config.yaml": (config, "config"),
        "pronunciation-lexicon.jsonl": (lexicon, "lexicon"),
        "teacher/vocab.json": (teacher / "vocab.json", "teacher"),
        "teacher/added_tokens.json": (teacher / "added_tokens.json", "teacher"),
    }
    missing = [str(path) for path, _ in sources.values() if not path.is_file()]
    if missing:
        raise SystemExit("Не найдены артефакты:\n  " + "\n  ".join(missing))
    if output.exists() and not force:
        raise SystemExit(f"{output} уже существует; повторите с --force для перезаписи")

    payloads = {name: read_artifact(path) for name, (path, _) in sources.items()}
    manifest = {
        "schema": "qa-artifacts/1",
        "model": MODEL,
        "files": [
            {"path": name, "role": role, "bytes": len(payloads[name]), "sha256": sha256(payloads[name])}
            for name, (_, role) in sources.items()
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + ".part")
    try:
        write_tarball(part, payloads, manifest)
        os.replace(part, output)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return manifest


def write_tarball(path: Path, payloads: dict[str, bytes], manifest: dict) -> None:
    mtime = int(os.environ.get("SOURCE_DATE_EPOCH") or 0)

    def entry(name: str, size: int, directory: bool = False) -> tarfile.TarInfo:
        info = tarfile.TarInfo(f"{MODEL}/{name}")
        info.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
        info.size = size
        info.mode = 0o755 if directory else 0o644
        info.mtime = mtime
        return info  # uid, gid = 0; uname, gname = "" — по умолчанию

    stored = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=mtime) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                tar.addfile(entry("", 0, directory=True))
                tar.addfile(entry("teacher/", 0, directory=True))
                for name in sorted(payloads):
                    tar.addfile(entry(name, len(payloads[name])), io.BytesIO(payloads[name]))
                tar.addfile(entry("manifest.json", len(stored)), io.BytesIO(stored))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Собрать релизный архив m10-ft-token.tar.gz")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt — чекпойнт модели")
    parser.add_argument("--lexicon", type=Path, required=True, help="pronunciation-lexicon.jsonl")
    parser.add_argument("--config", type=Path, default=TOOL_ROOT / "models" / MODEL / "config.yaml")
    parser.add_argument("--teacher", type=Path, default=TOOL_ROOT / "models" / MODEL / "teacher",
                        help="каталог с vocab.json и added_tokens.json")
    parser.add_argument("--output", type=Path, default=TOOL_ROOT / "artifacts" / f"{MODEL}.tar.gz")
    parser.add_argument("--force", action="store_true", help="перезаписать существующий архив")
    arguments = parser.parse_args(argv)
    manifest = build(arguments.checkpoint, arguments.config, arguments.lexicon,
                     arguments.teacher, arguments.output, force=arguments.force)
    total = sum(int(item["bytes"]) for item in manifest["files"])
    print(f"Собрано {arguments.output}: {len(manifest['files'])} файлов, "
          f"{total / 1024 / 1024:.1f} МБ")
    for item in manifest["files"]:
        print(f"  {item['path']}: {item['bytes']:,} байт  {item['sha256']}")
    print(f"  SHA256 архива: {sha256(arguments.output.read_bytes())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
