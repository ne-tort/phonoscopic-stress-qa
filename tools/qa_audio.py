#!/usr/bin/env python3
"""QA произнесения из командной строки: WAV/MP3 + ожидаемый текст → JSON-отчёт.

Один файл или manifest. WAV читается библиотекой, MP3/прочее декодируется внешним
FFmpeg во временный WAV 16 кГц mono; временный файл удаляется. Модель загружается
один раз, словарь ударений — подмножество только нужных словоформ.

Коды выхода: 0 — все PASS; 1 — есть FAIL; 2 — FAIL нет, но есть UNKNOWN;
3 — ошибка входа/модели/self-check. Вердикт берётся из контура ``--verdict``
(по умолчанию ``combined``; ``text`` — прежний строгий). Self-check включён по умолчанию.

Примеры::

    python tools/qa_audio.py --audio take.wav --text "Приве́т, мир" \
        --model models/phonoscopic-stress-v3 --output report.json

    python tools/qa_audio.py --manifest qa-manifest.json \
        --model models/phonoscopic-stress-v3 --output qa-reports --force
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT
sys.path.insert(0, str(PACKAGE_ROOT))

from stress_audio_qa import inventory  # noqa: E402
from stress_audio_qa.qa import MANIFEST_VERSION, QaEngine, QaItem, QaOptions, SCHEMA_VERSION  # noqa: E402
from stress_audio_qa.qa.report import dumps, report_to_dict, validate_report  # noqa: E402
from stress_audio_qa.qa.text import clean_text, expected_words  # noqa: E402
from stress_audio_qa.ruaccent import RuAccent  # noqa: E402
from stress_audio_qa.text_stress import parse_text  # noqa: E402
from stress_audio_qa.verdict import Verdict  # noqa: E402

ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
EXIT_PASS, EXIT_FAIL, EXIT_UNKNOWN, EXIT_ERROR = 0, 1, 2, 3


class CliError(Exception):
    """Ошибка входа или окружения; код выхода 3."""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise CliError(f"не читается текст {path}: {error}") from error


def _resolve(value: str, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if base is not None and (base / path).exists():
        return (base / path).resolve()
    if path.exists():
        return path.resolve()
    if (REPO_ROOT / path).exists():
        return (REPO_ROOT / path).resolve()
    return path.resolve()


def _manifest_items(path: Path, limit: int | None) -> list[QaItem]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CliError(f"manifest не читается: {error}") from error
    if not isinstance(payload, dict):
        raise CliError("manifest должен быть объектом")
    schema = payload.get("schemaVersion", payload.get("schema"))
    if schema != MANIFEST_VERSION:
        raise CliError(f"schemaVersion manifest: ожидается {MANIFEST_VERSION!r}, получено {schema!r}")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise CliError("manifest: items пуст или не список")
    items: list[QaItem] = []
    for position, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise CliError(f"manifest.items[{position}]: не объект")
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not ID_PATTERN.fullmatch(identifier):
            raise CliError(f"manifest.items[{position}].id: нужен [A-Za-z0-9._-]+")
        audio = raw.get("audio")
        if not isinstance(audio, str) or not audio:
            raise CliError(f"manifest.items[{position}].audio: нужна строка")
        text = raw.get("text")
        text_path = raw.get("textPath")
        if (text is None) == (text_path is None):
            raise CliError(f"manifest.items[{position}]: нужен ровно один из text/textPath")
        if text_path is not None:
            if not isinstance(text_path, str) or not text_path:
                raise CliError(f"manifest.items[{position}].textPath: нужна строка")
            text = _read_text(_resolve(text_path, path.parent))
        if not isinstance(text, str) or not text.strip():
            raise CliError(f"manifest.items[{position}]: текст пуст")
        meta = raw.get("meta")
        if meta is not None and not isinstance(meta, dict):
            raise CliError(f"manifest.items[{position}].meta: нужен объект")
        items.append(QaItem(identifier, _resolve(audio, path.parent), text, meta))
    if limit is not None:
        items = items[:limit]
    return items


def _single_item(args: argparse.Namespace) -> QaItem:
    if not args.audio:
        raise CliError("нужен --audio или --manifest")
    if bool(args.text) == bool(args.text_file):
        raise CliError("нужен ровно один из --text/--text-file")
    text = args.text if args.text is not None else _read_text(Path(args.text_file))
    if not isinstance(text, str) or not text.strip():
        raise CliError("текст пуст")
    identifier = args.id or Path(args.audio).stem
    if not ID_PATTERN.fullmatch(identifier):
        raise CliError("--id: нужен [A-Za-z0-9._-]+")
    return QaItem(identifier, _resolve(args.audio), text, None)


def _wanted_dictionary_words(items: list[QaItem], options: QaOptions) -> set[str]:
    """Слова без метки/ё с ≥2 гласными: только они требуют словаря."""
    wanted: set[str] = set()
    for item in items:
        cleaned, _, _ = clean_text(item.text, options.strip_brackets)
        for word in parse_text(cleaned):
            if word.foreign or word.n_vowels < 2 or "ё" in word.letters or any(word.marks):
                continue
            wanted.add(word.letters)
    return wanted


def _load_dictionary(directory: str | None, words: set[str]) -> RuAccent | None:
    if not directory or not words:
        return None
    path = _resolve(directory)
    if not path.is_dir():
        raise CliError(f"словарь не найден: {path}")
    print(f"Словарь ударений: {len(words)} словоформ из {path}", file=sys.stderr)
    return RuAccent.subset(path, words)


def _decode_with_ffmpeg(source: Path, target: Path, ffmpeg: str) -> None:
    """Внешний FFmpeg: 16 кГц mono PCM WAV; ошибка — CliError с хвостом stderr."""
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise CliError(f"FFmpeg не запускается ({ffmpeg}): {error}") from error
    if result.returncode != 0:
        tail = (result.stderr or "").strip().splitlines()[-3:]
        raise CliError(f"FFmpeg не декодировал {source}: {' | '.join(tail) or 'код ' + str(result.returncode)}")


def _check_report(report, self_check: bool) -> list[str]:
    payload = report_to_dict(report)
    if not self_check:
        return []
    errors = validate_report(payload)
    # Сериализация обязана быть строгой и без NaN даже при выключенном self-check.
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return errors


def _verdict_for(report, mode: str) -> Verdict:
    """Вердикт выбранного контура: text — строгий текстовый, combined — фонетика и ударение."""
    if report.summary.verdicts and mode in report.summary.verdicts:
        return report.summary.verdicts[mode]
    return report.summary.overall


def _exit_for(reports: list[Any], self_check_errors: int, mode: str = "combined") -> int:
    if self_check_errors:
        return EXIT_ERROR
    verdicts = [_verdict_for(report, mode) for report in reports]
    if any(value is Verdict.FAIL for value in verdicts):
        return EXIT_FAIL
    if any(value is Verdict.UNKNOWN for value in verdicts):
        return EXIT_UNKNOWN
    return EXIT_PASS


def _table(report, identifier: str) -> str:
    summary = report.summary
    verdicts = summary.verdicts or {"text": summary.overall}
    phonetic = summary.phonetic
    stress = summary.stress
    phonetic_text = "n/a" if phonetic is None or phonetic.score is None else f"{100.0 * phonetic.score:.1f}%"
    stress_text = "n/a" if stress is None or stress.accuracy is None else f"{100.0 * stress.accuracy:.1f}%"
    coverage = "n/a" if stress is None or stress.coverage is None else f"{100.0 * stress.coverage:.0f}%"
    return (
        f"{identifier:<24} combined={verdicts.get('combined', summary.overall).value:<7} "
        f"text={verdicts.get('text', summary.overall).value:<7} phon={phonetic_text:>6} "
        f"stress={stress_text:>6}/{coverage:>4} "
        f"words={summary.words:<4} exact={summary.exact:<4} sub={summary.substituted:<3} "
        f"miss={summary.missing:<3} extra={summary.extra:<3} boundary={summary.boundary:<3} "
        f"vowelFail={summary.vowel_fails:<3} stressN={summary.stress_pass}/{summary.stress_fail}/{summary.stress_unknown}"
    )


def _batch_summary(reports: list[tuple[QaItem, Any, list[str]]], model: str) -> dict[str, Any]:
    modes = ("text", "phonetic", "stress", "combined")
    counts = {mode: {verdict.value: 0 for verdict in Verdict} for mode in modes}
    for _, report, _ in reports:
        for mode in modes:
            counts[mode][_verdict_for(report, mode).value] += 1
    return {
        "schemaVersion": "audio-qa-summary/1",
        "model": model,
        "reports": len(reports),
        "overall": counts["text"],
        "verdicts": counts,
        "selfCheckErrors": sum(1 for _, _, errors in reports if errors),
        "items": [
            {
                "id": item.id,
                "overall": report.summary.overall.value,
                "verdicts": {mode: _verdict_for(report, mode).value for mode in modes},
                "phoneticPercent": None if report.summary.phonetic is None or report.summary.phonetic.score is None else round(100.0 * report.summary.phonetic.score, 1),
                "stressAccuracyPercent": None if report.summary.stress is None or report.summary.stress.accuracy is None else round(100.0 * report.summary.stress.accuracy, 1),
                "stressCoveragePercent": None if report.summary.stress is None or report.summary.stress.coverage is None else round(100.0 * report.summary.stress.coverage, 1),
                "words": report.summary.words,
                "exact": report.summary.exact,
                "substituted": report.summary.substituted,
                "missing": report.summary.missing,
                "extra": report.summary.extra,
                "boundary": report.summary.boundary,
                "vowelFails": report.summary.vowel_fails,
                "stressPass": report.summary.stress_pass,
                "stressFail": report.summary.stress_fail,
                "stressUnknown": report.summary.stress_unknown,
                "file": item.id + ".json",
                "selfCheck": errors,
            }
            for item, report, errors in reports
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QA произнесения: аудио + ожидаемый текст -> JSON")
    parser.add_argument("--audio", help="WAV/MP3/другой файл (MP3 — через FFmpeg)")
    parser.add_argument("--text", help="ожидаемый текст одной реплики")
    parser.add_argument("--text-file", help="файл ожидаемого текста (UTF-8)")
    parser.add_argument("--manifest", help=f"manifest {MANIFEST_VERSION}")
    parser.add_argument("--id", help="id отчёта для одиночного файла")
    parser.add_argument("--model", default=os.environ.get("STRESS_QA_MODEL", "models/phonoscopic-stress-v3"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dictionary", help="каталог RUAccent для слов без метки")
    parser.add_argument("--canonical", help="JSON-отчёт аудита с таблицей canonical")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    parser.add_argument("--output", default=None, help="файл отчёта, '-' — stdout, каталог для manifest")
    parser.add_argument("--force", action="store_true", help="перезаписать существующие отчёты")
    parser.add_argument("--limit", type=int, default=None, help="взять первые N элементов manifest")
    parser.add_argument("--no-self-check", action="store_true", help="не валидировать структуру отчёта")
    parser.add_argument("--keep-brackets", action="store_true", help="оставить содержимое [...] как речь")
    parser.add_argument(
        "--verdict", choices=("text", "phonetic", "stress", "combined"), default="combined",
        help="контур для exit code: text — строгий текстовый, combined — фонетика и ударение (по умолчанию)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.manifest and args.audio:
            raise CliError("--manifest и --audio несовместимы")
        if args.limit is not None and args.limit <= 0:
            raise CliError("--limit должен быть положительным")
        options = QaOptions(strip_brackets=not args.keep_brackets)
        items = _manifest_items(_resolve(args.manifest), args.limit) if args.manifest else [_single_item(args)]
        dictionary = _load_dictionary(args.dictionary, _wanted_dictionary_words(items, options))
        if dictionary is not None:
            options = replace(options, dictionary=dictionary)
        model_path = _resolve(args.model)
        if not model_path.is_dir():
            raise CliError(f"каталог модели не найден: {model_path}")
        engine = QaEngine.load(model_path, device=args.device, options=options, canonical_path=_resolve(args.canonical) if args.canonical else None)
        batch = bool(args.manifest)
        output = args.output if args.output is not None else ("qa-reports" if batch else "-")
        if batch and output == "-":
            raise CliError("для manifest --output должен быть каталогом, не '-'")
        output_path = None if output == "-" else _resolve(output)
        if batch and not args.force and output_path.exists() and any(output_path.iterdir()):
            raise CliError(f"каталог отчётов не пуст: {output_path}; добавьте --force")
        if not batch and output_path is not None and output_path.exists() and not args.force:
            raise CliError(f"файл уже существует: {output_path}; добавьте --force")

        collected: list[tuple[QaItem, Any, list[str]]] = []
        with tempfile.TemporaryDirectory(prefix="qa-audio-") as temporary:
            for item in items:
                source = Path(item.audio)
                if not source.exists():
                    raise CliError(f"аудио не найдено: {source}")
                if source.suffix.lower() in (".wav", ".wave"):
                    working = source
                else:
                    working = Path(temporary) / f"{item.id}.wav"
                    _decode_with_ffmpeg(source, working, args.ffmpeg)
                report = engine.analyze_file(working, item.text, meta=item.meta)
                report.meta = {**(item.meta or {}), "id": item.id, "sourcePath": str(source)}
                errors = _check_report(report, not args.no_self_check)
                collected.append((item, report, errors))
                print(_table(report, item.id), file=sys.stderr if not batch else sys.stdout)
                for error in errors:
                    print(f"self-check {item.id}: {error}", file=sys.stderr)
                if batch:
                    payload = report_to_dict(report)
                    target = output_path / f"{item.id}.json"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        if not batch:
            _, report, _ = collected[0]
            if output == "-":
                print(dumps(report), end="")
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(dumps(report) + "\n", encoding="utf-8")
        else:
            summary = _batch_summary(collected, str(model_path))
            (output_path / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
            )
            print(f"summary: {output_path / 'summary.json'}", file=sys.stderr)
        return _exit_for([report for _, report, _ in collected], sum(1 for _, _, errors in collected if errors), args.verdict)
    except CliError as error:
        print(f"ошибка: {error}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as error:  # модель/аудио/непредвиденное — не выдавать ложный PASS
        print(f"ошибка выполнения: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
