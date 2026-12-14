#!/usr/bin/env python3
"""Скачать веса моделей из GitHub Release и проверить SHA256.

По умолчанию — обе модели:

* ``models/phonoscopic-stress-v3/model.safetensors`` — полная CTC-модель;
* ``models/m10-ft-token/`` — компактная модель, конфиг, лексикон и словарь.

Файл качается во временный ``.part`` и переименовывается на место только после
проверки хеша. Повторный запуск ничего не качает, если файлы на месте и хеши
совпадают. Архив распаковывается во временный каталог: абсолютные пути, ``..``
и ссылки отклоняются, хеши из ``manifest.json`` проверяются до того, как файлы
попадут в каталог модели. Прочие файлы каталога (например, ``README.md``)
не трогаются.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CHUNK = 8 * 1024 * 1024
BASE_URL = "https://github.com/ne-tort/phonoscopic-stress-qa/releases/download"

V3_NAME = "phonoscopic-stress-v3"
V3_URL = f"{BASE_URL}/v0.1.0/model.safetensors"
V3_SHA256 = "e2a32d662bddfa7cafb8a54e583f4c6c76da0f02e51b875007aaddb90e8dd72e"

M10_NAME = "m10-ft-token"
M10_URL = f"{BASE_URL}/v0.2.0/m10-ft-token.tar.gz"
M10_SHA256 = "45472d882dcfd13b8a81b6e688b147f2ff8a57e612c5c18da66b342670ef88f4"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, dest: Path, expected: str, *, force: bool = False) -> None:
    if dest.exists() and not force:
        actual = sha256_file(dest)
        if actual.lower() == expected.lower():
            print(f"Уже скачано: {dest} (SHA256 OK)")
            return
        print(f"Файл есть, но SHA256 другой — перекачиваю: {dest}", file=sys.stderr)

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "phonoscopic-stress-qa/0.2"})
    print(f"Скачивание: {url}")
    with urllib.request.urlopen(request) as response, part.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        next_report = 5
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            handle.write(block)
            done += len(block)
            if total:
                percent = done * 100 // total
                if percent >= next_report:
                    print(f"  {percent:3d}%  {done / 2**20:.0f} / {total / 2**20:.0f} МиБ", flush=True)
                    next_report = (percent // 5 + 1) * 5
    if total and done != total:
        part.unlink(missing_ok=True)
        raise SystemExit(f"Размер не совпал: получено {done}, ожидалось {total}")

    actual = sha256_file(part)
    if actual.lower() != expected.lower():
        part.unlink(missing_ok=True)
        raise SystemExit(f"SHA256 не совпал:\n  получено {actual}\n  ожидалось {expected}")
    os.replace(part, dest)
    print(f"Готово: {dest} ({dest.stat().st_size / 2**20:.1f} МиБ, SHA256 OK)")


def manifest_problems(directory: Path) -> list[str]:
    """Сверить файлы ``directory`` с ``manifest.json``; вернуть список расхождений."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return [f"нет manifest.json в {directory}"]
    try:
        items = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
        if not isinstance(items, list) or not items:
            raise ValueError("пустой список files")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [f"manifest.json не читается: {error}"]
    problems = []
    for item in items:
        path = directory / str(item["path"])
        if not path.is_file():
            problems.append(f"нет файла из манифеста: {path}")
        elif sha256_file(path).lower() != str(item["sha256"]).lower():
            problems.append(f"SHA256 не совпал: {path}")
    return problems


def extract_archive(archive: Path, destination: Path) -> int:
    """Распаковать архив в ``destination``; вернуть число записанных файлов.

    Файлы переносятся по одному, только после проверки манифеста; остальное
    содержимое ``destination`` не трогается.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".m10-") as temp:
        temp_path = Path(temp).resolve()
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                if not (member.isfile() or member.isdir()):
                    raise SystemExit(f"Неподдерживаемый элемент в архиве: {member.name}")
                if not (temp_path / member.name).resolve().is_relative_to(temp_path):
                    raise SystemExit(f"Небезопасный путь в архиве: {member.name}")
            if hasattr(tarfile, "data_filter"):
                tar.extractall(temp_path, filter="data")
            else:  # Python < 3.12: пути и типы уже проверены выше
                tar.extractall(temp_path)
        source = temp_path / M10_NAME
        if not source.is_dir():
            raise SystemExit(f"В архиве нет каталога {M10_NAME}/")
        problems = manifest_problems(source)
        if problems:
            raise SystemExit("Архив не прошёл проверку манифеста:\n  " + "\n  ".join(problems))
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
            written += 1
    return written


def ensure_m10(url: str, expected: str, models: Path, *, force: bool = False) -> None:
    destination = models / M10_NAME
    problems = manifest_problems(destination)
    if problems and problems != [f"нет manifest.json в {destination}"]:
        print("Файлы модели не совпали с манифестом, качаю заново:\n  " + "\n  ".join(problems),
              file=sys.stderr)
    if not problems and not force:
        print(f"Уже распаковано: {destination} (манифест проверен)")
        return

    archive = models / f"{M10_NAME}.tar.gz"
    fetch(url, archive, expected, force=force)
    try:
        written = extract_archive(archive, destination)
    finally:
        archive.unlink(missing_ok=True)
    problems = manifest_problems(destination)
    if problems:
        raise SystemExit("Каталог модели не прошёл проверку манифеста:\n  " + "\n  ".join(problems))
    print(f"Распаковано: {destination} ({written} файлов, манифест проверен)")


def main(argv: list[str] | None = None, *, models: Path | None = None) -> int:
    models = MODELS if models is None else Path(models)
    parser = argparse.ArgumentParser(description="Скачать веса моделей из GitHub Release и проверить SHA256.")
    parser.add_argument("--model", choices=("all", "v3", "m10"), default="all")
    parser.add_argument("--v3-url", default=V3_URL, help="URL весов v3 (зеркало или file://)")
    parser.add_argument("--m10-url", default=M10_URL, help="URL архива m10 (зеркало или file://)")
    parser.add_argument("--m10-sha256", default=M10_SHA256, help="ожидаемый SHA256 архива m10")
    parser.add_argument("--force", action="store_true", help="скачать заново, даже если файлы уже на месте")
    args = parser.parse_args(argv)

    if args.model in ("all", "v3"):
        fetch(args.v3_url, models / V3_NAME / "model.safetensors", V3_SHA256, force=args.force)
    if args.model in ("all", "m10"):
        ensure_m10(args.m10_url, args.m10_sha256, models, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
