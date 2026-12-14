#!/usr/bin/env python3
"""HTTP-сервис лёгкого QA на компактной модели m10-ft-token.

Один процесс держит ``PronunciationQa`` и отдаёт конверт
``audio-qa-service/1``:

* ``GET /health`` — модель, устройство, потоки и честные capabilities;
* ``POST /analyze`` — base64-аудио + реплики → word-level таймкоды, ударение
  и привязка слов к репликам.

Модель одна, анализ сериализован блокировкой. В отличие от полного QA здесь нет
фонетической и гласной голов: ``phonetic``/``sound`` не выдумываются.

Контракт, лимиты и коды ошибок — ``docs/http-service.md``.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.mobile.encoder import AudioTooLongError  # noqa: E402
from stress_audio_qa.pronunciation import PronunciationQa, QaOptions  # noqa: E402
from stress_audio_qa.pronunciation.service_contract import (  # noqa: E402
    SERVICE_SCHEMA,
    analyze_segments,
)
from stress_audio_qa.pronunciation.options import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    DEFAULT_LEXICON,
    DEFAULT_TEACHER,
)

MAX_BODY_BYTES = 48 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
MAX_SEGMENTS = 500
MAX_ID_CHARS = 200
AUDIO_SUFFIXES = {".wav", ".wave", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".bin"}
LOG = logging.getLogger("pronunciation-qa-service")


def _audio_suffix(audio: bytes, filename: str | None) -> str:
    """Суффикс временного файла: FFmpeg выбирает по нему демуксер.

    ``.bin`` у части MP3 с крупным ID3-тегом не даёт найти поток, поэтому
    ID3-заголовок и MPEG-синхронизация при неизвестном расширении дают ``.mp3``.
    """
    suffix = Path(filename or "").suffix.lower()
    if suffix in AUDIO_SUFFIXES and suffix != ".bin":
        return suffix
    if audio.startswith(b"ID3") or (
        len(audio) >= 2 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0
    ):
        return ".mp3"
    return suffix if suffix in AUDIO_SUFFIXES else ".bin"


class ClientError(Exception):
    """Ошибка запроса: HTTP-статус, машинный код и сообщение."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class Analyzer:
    """Модель + временный файл; ``analyze`` — единственная точка входа для HTTP."""

    def __init__(
        self,
        qa: PronunciationQa,
        *,
        model_name: str,
        model_path: str,
        device: str,
        threads: int | None,
        max_audio_seconds: float = 600.0,
        strip_brackets: bool = True,
    ):
        self.qa = qa
        self.model_name = model_name
        self.model_path = model_path
        # Движок разрешает «auto» в cuda/cpu при загрузке — отдаём его значение.
        self.device = str(getattr(qa, "device", "") or device)
        self.threads = threads
        # Целиком движок не примет запись длиннее таблицы позиций модели:
        # сработает меньший из пределов — его и называем клиентам.
        engine_limit = qa.max_audio_seconds
        if engine_limit is not None:
            max_audio_seconds = min(max_audio_seconds, engine_limit)
        self.max_audio_seconds = max_audio_seconds
        self.strip_brackets = strip_brackets
        self.lock = threading.Lock()
        self.requests = 0
        self.started = time.time()

    def model_info(self) -> dict[str, Any]:
        return {
            "name": self.model_name,
            "path": str(Path(self.model_path).resolve()),
            "device": self.device,
            "threads": self.threads,
            "schema": "pronunciation-qa/1",
        }

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "schema": SERVICE_SCHEMA,
            "model": self.model_info(),
            "capabilities": {
                "stress": True,
                "timings": True,
                "phonetic": False,
                "vowels": False,
                "pronunciation": True,
            },
            "limits": {"maxAudioSeconds": self.max_audio_seconds},
            "uptimeSeconds": round(time.time() - self.started, 1),
            "requests": self.requests,
        }

    def analyze(
        self,
        audio: bytes,
        filename: str | None,
        segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        suffix = _audio_suffix(audio, filename)
        handle, path = tempfile.mkstemp(prefix="pron-qa-", suffix=suffix)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(audio)
            with self.lock:
                self.requests += 1
                try:
                    result = analyze_segments(
                        self.qa, path, segments, strip_brackets=self.strip_brackets
                    )
                except AudioTooLongError as error:
                    raise ClientError(422, "audio_too_long", str(error)) from error
                except (ValueError, RuntimeError, OSError) as error:
                    raise ClientError(422, "analysis_failed", str(error)) from error
            duration = result.get("durationMs")
            if isinstance(duration, (int, float)) and duration > self.max_audio_seconds * 1000.0:
                raise ClientError(
                    422, "audio_too_long",
                    f"Аудио {duration / 1000.0:.1f} с длиннее лимита "
                    f"{self.max_audio_seconds:.1f} с.",
                )
            # В конверте — тот же блок model, что в /health; пути к файлам
            # модели остаются в report.model.
            result["model"] = self.model_info()
            return result
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


def _validate_segments(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ClientError(400, "segments_required", "Нужен непустой массив segments.")
    if len(value) > MAX_SEGMENTS:
        raise ClientError(400, "too_many_segments", f"Не больше {MAX_SEGMENTS} реплик.")
    result = []
    seen = set()
    total_chars = 0
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ClientError(400, "invalid_segment", f"segments[{index}]: нужен объект.")
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id or len(item_id) > MAX_ID_CHARS:
            raise ClientError(400, "invalid_segment_id",
                              f"segments[{index}].id: непустая строка до {MAX_ID_CHARS} знаков.")
        if item_id in seen:
            raise ClientError(400, "duplicate_segment_id", f"Повтор id {item_id!r}.")
        seen.add(item_id)
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ClientError(400, "invalid_segment_text",
                              f"segments[{index}].text: нужен непустой текст.")
        spoken = item.get("spokenText")
        if spoken is not None and not isinstance(spoken, str):
            raise ClientError(400, "invalid_segment_text",
                              f"segments[{index}].spokenText: ожидается строка.")
        total_chars += len(text) + len(spoken or "")
        if total_chars > MAX_TEXT_CHARS:
            raise ClientError(400, "text_too_long", f"Текст длиннее {MAX_TEXT_CHARS} знаков.")
        result.append({
            "id": item_id,
            "text": text,
            **({"spokenText": spoken} if isinstance(spoken, str) and spoken else {}),
        })
    return result


def _decode_audio(value: Any) -> bytes:
    if not isinstance(value, str) or not value:
        raise ClientError(400, "audio_required", "Нужен base64-аудио в audioBase64.")
    try:
        audio = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ClientError(400, "invalid_audio", "audioBase64 не является корректным base64.") from error
    if not audio:
        raise ClientError(400, "invalid_audio", "audioBase64 декодировался в пустые данные.")
    return audio


def create_server(analyzer: Analyzer, host: str, port: int) -> ThreadingHTTPServer:
    """Собрать HTTP-сервер; отдельная функция нужна тестам без модели."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "pronunciation-qa-service/1"

        def log_message(self, fmt: str, *args: Any) -> None:
            LOG.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, code: str, message: str) -> None:
            self._send(status, {"ok": False, "error": code, "message": message})

        def _read_json(self) -> Any:
            length = self.headers.get("content-length")
            if length is None:
                raise ClientError(411, "length_required", "Нужен Content-Length.")
            try:
                size = int(length)
            except ValueError as error:
                raise ClientError(400, "invalid_length", "Content-Length не число.") from error
            if size < 0:
                raise ClientError(400, "invalid_length", "Content-Length отрицательный.")
            if size > MAX_BODY_BYTES:
                raise ClientError(413, "body_too_large", f"Тело больше {MAX_BODY_BYTES} байт.")
            raw = self.rfile.read(size)
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ClientError(400, "invalid_json", "Тело не является JSON.") from error

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(HTTPStatus.OK, self.server.analyzer.health())
            else:
                self._error(404, "not_found", "Неизвестный маршрут.")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/analyze":
                self._error(404, "not_found", "Неизвестный маршрут.")
                return
            try:
                payload = self._read_json()
                if not isinstance(payload, dict):
                    raise ClientError(400, "invalid_json", "Ожидается JSON-объект.")
                audio = _decode_audio(payload.get("audioBase64"))
                segments = _validate_segments(payload.get("segments"))
                filename = payload.get("filename")
                if filename is not None and not isinstance(filename, str):
                    raise ClientError(400, "invalid_filename", "filename должен быть строкой.")
                result = self.server.analyzer.analyze(audio, filename, segments)
                self._send(HTTPStatus.OK, result)
            except ClientError as error:
                self._error(error.status, error.code, error.message)
            except Exception as error:  # noqa: BLE001
                LOG.exception("Неожиданная ошибка /analyze")
                self._error(500, "internal_error", str(error)[:300])

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.analyzer = analyzer
    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HTTP-сервис лёгкого QA произношения")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--lexicon", default=str(DEFAULT_LEXICON))
    parser.add_argument("--teacher", default=str(DEFAULT_TEACHER))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--threads", type=int, default=2,
                        help="torch.set_num_threads (0 — не ограничивать)")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_PATH", "ffmpeg"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--max-audio-seconds", type=float, default=600.0)
    parser.add_argument("--keep-brackets", action="store_true",
                        help="не вырезать содержимое […] (по умолчанию вырезается)")
    parser.add_argument("--no-g2p-oov", action="store_false", dest="g2p_oov",
                        help="не оценивать OOV-слова через G2P")
    parser.set_defaults(g2p_oov=True)
    parser.add_argument("--log-level", default="INFO",
                        choices=("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"))
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, arguments.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    threads = arguments.threads or None
    options = QaOptions(
        config=Path(arguments.config),
        checkpoint=Path(arguments.checkpoint),
        lexicon=Path(arguments.lexicon),
        teacher=Path(arguments.teacher),
        device=arguments.device,
        threads=threads,
        strip_brackets=not arguments.keep_brackets,
        ffmpeg=arguments.ffmpeg,
        g2p_oov=arguments.g2p_oov,
    )
    started = time.perf_counter()
    qa = PronunciationQa(options)
    LOG.info("Модель загружена за %.2f с: %s", time.perf_counter() - started,
             options.model_name)
    analyzer = Analyzer(
        qa,
        model_name=options.model_name,
        model_path=str(Path(arguments.checkpoint).resolve().parent),
        device=arguments.device,
        threads=threads,
        max_audio_seconds=arguments.max_audio_seconds,
        strip_brackets=not arguments.keep_brackets,
    )
    server = create_server(analyzer, arguments.host, arguments.port)

    def stop(_signum, _frame):
        LOG.info("Остановка QA-сервиса")
        threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
    except ValueError:
        pass
    LOG.info("QA-сервис слушает http://%s:%d", arguments.host, arguments.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
