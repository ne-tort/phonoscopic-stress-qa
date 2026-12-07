#!/usr/bin/env python3
"""Скачать веса `phonoscopic-stress-v3` из GitHub Release и проверить SHA256.

По умолчанию кладёт файл в `models/phonoscopic-stress-v3/model.safetensors`.
Скачивание идёт во временный `.part`, затем атомарная замена. Если файл уже
есть и хеш совпадает, повторно ничего не скачивается.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/ne-tort/phonoscopic-stress-qa/releases/download/v0.1.0/model.safetensors"
SHA256 = "e2a32d662bddfa7cafb8a54e583f4c6c76da0f02e51b875007aaddb90e8dd72e"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "phonoscopic-stress-v3" / "model.safetensors"
CHUNK = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, expected: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.exists():
        part.unlink()

    request = urllib.request.Request(url, headers={"User-Agent": "phonoscopic-stress-qa/0.1"})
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
                    print(f"  {percent:3d}%  {done / 2**30:.2f} / {total / 2**30:.2f} ГиБ", flush=True)
                    next_report = (percent // 5 + 1) * 5
    if total and done != total:
        part.unlink(missing_ok=True)
        raise SystemExit(f"Размер не совпал: получено {done}, ожидалось {total}")

    actual = sha256_file(part)
    if actual.lower() != expected.lower():
        part.unlink(missing_ok=True)
        raise SystemExit(f"SHA256 не совпал:\n  получено {actual}\n  ожидалось {expected}")
    os.replace(part, dest)
    print(f"Готово: {dest} ({dest.stat().st_size / 2**30:.2f} ГиБ, SHA256 OK)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL, help="URL ассета релиза")
    parser.add_argument("--sha256", default=SHA256, help="ожидаемый SHA256")
    parser.add_argument("--dest", type=Path, default=DEST, help="куда сохранить model.safetensors")
    parser.add_argument("--force", action="store_true", help="скачать заново, даже если файл уже есть")
    args = parser.parse_args(argv)

    dest: Path = args.dest
    if dest.exists() and not args.force:
        actual = sha256_file(dest)
        if actual.lower() == args.sha256.lower():
            print(f"Уже скачано: {dest} (SHA256 OK)")
            return 0
        print(f"Файл есть, но SHA256 другой — перекачиваю: {dest}", file=sys.stderr)

    print(f"Скачивание: {args.url}")
    download(args.url, dest, args.sha256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
