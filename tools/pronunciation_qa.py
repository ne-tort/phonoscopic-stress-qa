#!/usr/bin/env python3
"""Проверка произношения по известному тексту: одиночный файл, пакет, JSONL-serve.

    python -I tools/pronunciation_qa.py --audio take.wav \
        --text "Ну как, снова…" --out report.json

    python -I tools/pronunciation_qa.py --manifest items.jsonl --out reports.jsonl

    python -I tools/pronunciation_qa.py --serve < requests.jsonl

``--serve`` держит модель в памяти: строка stdin ``{id,audio,text,stress?,meta?}``
→ строка stdout с отчётом ``pronunciation-qa/1`` или ``{id,error}``. Это путь
интеграции для внешнего процесса без HTTP и новых зависимостей.

Коды возврата: 0 — OK, 4 — ISSUES, 3 — UNKNOWN, 2 — ошибка аргументов,
1 — ошибка выполнения. ``--allow-issues`` превращает 4 в 0; на UNKNOWN не влияет.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.pronunciation import (  # noqa: E402
    ChunkedOptions,
    PronunciationQa,
    QaOptions,
)
from stress_audio_qa.pronunciation.options import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    DEFAULT_LEXICON,
    DEFAULT_TEACHER,
)
from stress_audio_qa.pronunciation.report import dumps, validate_report  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_UNKNOWN = 3
EXIT_ISSUES = 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Проверка произношения по известному тексту")
    source = parser.add_argument_group("источник")
    source.add_argument("--audio", help="WAV/MP3/… (не-WAV — через FFmpeg)")
    source.add_argument("--text", help="ожидаемый текст; акуты/+/ё допустимы")
    source.add_argument("--text-file", help="UTF-8 файл с ожидаемым текстом")
    source.add_argument("--manifest", help="JSONL или JSON {items:[…]} с полями id/audio/text")
    source.add_argument("--serve", action="store_true", help="JSONL по stdin/stdout, модель тёплая")
    source.add_argument("--stress", help="JSON-массив номеров ударной гласной по словам (null — из текста)")
    source.add_argument("--id", help="идентификатор отчёта")
    source.add_argument("--meta", help="JSON-объект метаданных")

    model = parser.add_argument_group("модель")
    model.add_argument("--config", default=str(DEFAULT_CONFIG))
    model.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    model.add_argument("--lexicon", default=str(DEFAULT_LEXICON))
    model.add_argument("--teacher", default=str(DEFAULT_TEACHER))
    model.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    model.add_argument("--threads", type=int, help="torch.set_num_threads")
    model.add_argument("--skip-penalty", type=float, default=6.0)
    model.add_argument("--extra-insertion-run", type=int, default=2)
    model.add_argument("--ffmpeg", default="ffmpeg")
    model.add_argument(
        "--no-g2p-oov", action="store_false", dest="g2p_oov",
        help="не оценивать OOV-слова через rule-based G2P (они останутся UNKNOWN)",
    )
    model.set_defaults(g2p_oov=True)

    chunked = parser.add_argument_group("chunked (приближение, не стриминг)")
    chunked.add_argument("--chunked", action="store_true", help="блочный прогон вместо полного")
    chunked.add_argument("--block-ms", type=int, default=640)
    chunked.add_argument("--context-ms", type=int, default=640)
    chunked.add_argument("--left-frames", type=int, default=32)

    output = parser.add_argument_group("вывод")
    output.add_argument("--out", default="-", help="JSON/JSONL файл или '-' для stdout")
    output.add_argument("--allow-issues", action="store_true", help="вернуть 0 при ISSUES")
    output.add_argument("--raw-npz", help="сохранить mel/logits/stress (одиночный режим)")
    output.add_argument("--raw-dir", help="каталог npz для пакета/serve")
    return parser


def parse_json(raw: str | None, expected: type, name: str) -> Any:
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name}: некорректный JSON: {error}") from error
    if not isinstance(value, expected):
        raise ValueError(f"{name}: ожидается {expected.__name__}")
    return value


def options_from(args: argparse.Namespace) -> QaOptions:
    chunked = None
    if args.chunked:
        chunked = ChunkedOptions(
            block_ms=args.block_ms,
            context_ms=args.context_ms,
            left_frames=args.left_frames,
        )
    return QaOptions(
        config=Path(args.config),
        checkpoint=Path(args.checkpoint),
        lexicon=Path(args.lexicon),
        teacher=Path(args.teacher),
        device=args.device,
        threads=args.threads,
        skip_penalty=args.skip_penalty,
        extra_insertion_run=args.extra_insertion_run,
        ffmpeg=args.ffmpeg,
        chunked=chunked,
        include_raw=bool(args.raw_npz or args.raw_dir),
        g2p_oov=bool(args.g2p_oov),
    )


def summary(report: dict[str, Any]) -> str:
    verdict = report.get("verdict") or {}
    counts = report.get("counts") or {}
    issues: dict[str, int] = {}
    for issue in report.get("issues") or []:
        kind = str(issue.get("type"))
        issues[kind] = issues.get(kind, 0) + 1
    return (
        f"status={verdict.get('status')} pronunciation={verdict.get('pronunciation')} "
        f"completeness={verdict.get('completeness')} stress={verdict.get('stress')} "
        f"words={counts.get('expectedWords', 0)} phones={counts.get('expectedPhones', 0)} "
        f"issues={issues or '—'}"
    )


def exit_code(report: dict[str, Any], allow_issues: bool) -> int:
    status = str((report.get("verdict") or {}).get("status"))
    if status == "ok":
        return EXIT_OK
    if status == "issues":
        return EXIT_OK if allow_issues else EXIT_ISSUES
    return EXIT_UNKNOWN


def _write_report(report: dict[str, Any], out: str, stdout: TextIO, stderr: TextIO) -> None:
    payload = dumps(report)
    if out == "-":
        print(payload, file=stdout)
    else:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload + "\n", encoding="utf-8")
        print(f"отчёт: {target}", file=stderr)


def _line(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, allow_nan=False)


def _error_line(item_id: Any, error: Exception) -> str:
    return json.dumps(
        {"id": item_id, "error": {"type": type(error).__name__, "message": str(error)}},
        ensure_ascii=False,
    )


def _safe_id(value: Any, fallback: str) -> str:
    text = str(value) if value not in (None, "") else fallback
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in text)


def _save_raw(analysis: Any, raw_dir: str | None, raw_npz: str | None, item_id: Any, index: int) -> None:
    if raw_npz:
        analysis.raw_npz(raw_npz)
        return
    if raw_dir:
        name = _safe_id(item_id, f"item-{index}")
        analysis.raw_npz(Path(raw_dir) / f"{name}.npz")


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Прочитать JSONL или JSON-объект ``{items:[…]}``."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            document = None
        if isinstance(document, dict) and isinstance(document.get("items"), list):
            return [dict(item) for item in document["items"]]
    items = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"manifest строка {number}: {error}") from error
        if not isinstance(item, dict):
            raise ValueError(f"manifest строка {number}: ожидается объект")
        items.append(item)
    return items


def _item_args(item: dict[str, Any]) -> tuple[str, str, Any, Any, Any]:
    if not isinstance(item.get("audio"), str) or not item["audio"]:
        raise ValueError("нужно поле audio (путь)")
    if not isinstance(item.get("text"), str) or not item["text"].strip():
        raise ValueError("нужно непустое поле text")
    return item["audio"], item["text"], item.get("id"), item.get("stress"), item.get("meta")


def run_single(args: argparse.Namespace, qa: Any, stdout: TextIO, stderr: TextIO) -> int:
    if args.raw_dir:
        print("--raw-dir только для --manifest/--serve", file=stderr)
        return EXIT_USAGE
    has_text = args.text is not None
    has_file = args.text_file is not None
    if has_text == has_file:
        print("нужен ровно один из --text/--text-file", file=stderr)
        return EXIT_USAGE
    text = args.text if has_text else Path(args.text_file).read_text(encoding="utf-8")
    if not text.strip():
        print("текст пуст", file=stderr)
        return EXIT_USAGE
    try:
        stress = parse_json(args.stress, list, "--stress")
        meta = parse_json(args.meta, dict, "--meta")
        analysis = qa.analyze_file(
            args.audio, text, stress=stress, item_id=args.id, meta=meta,
        )
        errors = validate_report(analysis.report)
        if errors:
            raise RuntimeError("отчёт не прошёл self-check: " + "; ".join(errors[:5]))
        _save_raw(analysis, None, args.raw_npz, args.id, 0)
    except Exception as error:
        print(f"ошибка выполнения: {type(error).__name__}: {error}", file=stderr)
        return EXIT_ERROR
    _write_report(analysis.report, args.out, stdout, stderr)
    print(summary(analysis.report), file=stderr)
    return exit_code(analysis.report, args.allow_issues)


def run_batch(args: argparse.Namespace, qa: Any, stdout: TextIO, stderr: TextIO) -> int:
    if args.raw_npz:
        print("--raw-npz только для одиночного режима; используйте --raw-dir", file=stderr)
        return EXIT_USAGE
    try:
        items = read_manifest(args.manifest)
    except Exception as error:
        print(f"manifest: {type(error).__name__}: {error}", file=stderr)
        return EXIT_ERROR
    if not items:
        print("manifest пуст", file=stderr)
        return EXIT_USAGE

    if args.out == "-":
        target = stdout
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        target = open(out_path, "w", encoding="utf-8", newline="\n")
    had_error = had_issues = had_unknown = ok = 0
    try:
        for index, item in enumerate(items):
            try:
                audio, text, item_id, stress, meta = _item_args(item)
                analysis = qa.analyze_file(
                    audio, text, stress=stress, item_id=item_id, meta=meta,
                )
                errors = validate_report(analysis.report)
                if errors:
                    raise RuntimeError("отчёт не прошёл self-check: " + "; ".join(errors[:5]))
                _save_raw(analysis, args.raw_dir, None, item_id, index)
                print(_line(analysis.report), file=target)
                status = str(analysis.report["verdict"]["status"])
                ok += status == "ok"
                had_issues += status == "issues"
                had_unknown += status == "unknown"
            except Exception as error:
                had_error += 1
                print(_error_line(item.get("id") if isinstance(item, dict) else None, error), file=target)
                print(f"элемент {index}: {type(error).__name__}: {error}", file=stderr)
            target.flush()
    finally:
        if target is not stdout:
            target.close()
    print(
        f"готово: ok={ok} issues={had_issues} unknown={had_unknown} errors={had_error}",
        file=stderr,
    )
    if had_error:
        return EXIT_ERROR
    if had_issues:
        return EXIT_OK if args.allow_issues else EXIT_ISSUES
    if had_unknown:
        return EXIT_UNKNOWN
    return EXIT_OK


def run_serve(args: argparse.Namespace, qa: Any, stdin: TextIO, stdout: TextIO, stderr: TextIO) -> int:
    print(f"serve: модель загружена за {getattr(qa, 'load_ms', 0.0):.0f} мс", file=stderr)
    count = errors = 0
    for number, line in enumerate(stdin, 1):
        if not line.strip():
            continue
        count += 1
        item = None
        try:
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError("ожидается JSON-объект")
            audio, text, item_id, stress, meta = _item_args(item)
            analysis = qa.analyze_file(audio, text, stress=stress, item_id=item_id, meta=meta)
            errors_found = validate_report(analysis.report)
            if errors_found:
                raise RuntimeError("отчёт не прошёл self-check: " + "; ".join(errors_found[:5]))
            _save_raw(analysis, args.raw_dir, None, item_id, number)
            print(_line(analysis.report), file=stdout)
        except Exception as error:  # один плохой элемент не должен ронять процесс
            errors += 1
            item_id = item.get("id") if isinstance(item, dict) else None
            print(_error_line(item_id, error), file=stdout)
            print(f"строка {number}: {type(error).__name__}: {error}", file=stderr)
        stdout.flush()
    print(f"serve завершён: запросов={count} ошибок={errors}", file=stderr)
    return EXIT_OK


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    qa_factory: Any | None = None,
) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:  # argparse: --help или ошибка синтаксиса
        return int(error.code or 0)

    modes = [bool(args.audio), bool(args.manifest), bool(args.serve)]
    if sum(modes) > 1:
        print("выберите один режим: --audio+текст, --manifest или --serve", file=stderr)
        return EXIT_USAGE
    if args.serve and (args.audio or args.manifest):
        print("--serve не сочетается с --audio/--manifest", file=stderr)
        return EXIT_USAGE
    if args.manifest and (args.audio or args.text or args.text_file):
        print("--manifest не сочетается с --audio/--text", file=stderr)
        return EXIT_USAGE
    if not any(modes):
        print("нужен --audio, --manifest или --serve", file=stderr)
        return EXIT_USAGE
    if args.audio and not (args.text or args.text_file):
        print("нужен ровно один из --text/--text-file", file=stderr)
        return EXIT_USAGE
    if not args.audio and (args.text or args.text_file):
        print("--text/--text-file только вместе с --audio", file=stderr)
        return EXIT_USAGE
    if args.manifest and args.raw_npz:
        print("--raw-npz только для одиночного режима; используйте --raw-dir", file=stderr)
        return EXIT_USAGE
    if args.serve and args.raw_npz:
        print("--raw-npz только для одиночного режима; используйте --raw-dir", file=stderr)
        return EXIT_USAGE

    try:
        options = options_from(args)
    except Exception as error:
        print(f"настройки: {type(error).__name__}: {error}", file=stderr)
        return EXIT_USAGE

    try:
        qa = qa_factory(options) if qa_factory else PronunciationQa(options)
    except Exception as error:
        print(f"загрузка модели: {type(error).__name__}: {error}", file=stderr)
        return EXIT_ERROR

    if args.serve:
        return run_serve(args, qa, stdin, stdout, stderr)
    if args.manifest:
        return run_batch(args, qa, stdout, stderr)
    return run_single(args, qa, stdout, stderr)


if __name__ == "__main__":
    raise SystemExit(main())
