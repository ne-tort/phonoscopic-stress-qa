#!/usr/bin/env python3
"""HTTP-сервис полного фонемного QA на модели phonoscopic-stress-v3.

Один процесс держит загруженную модель и отвечает по HTTP:

* ``GET /health`` — модель, устройство, версия схемы и capabilities;
* ``POST /analyze`` — base64-аудио + реплики → таймкоды слов, привязка к
  репликам и полный отчёт ``audio-qa/1``.

Модель одна, анализ сериализован блокировкой: GPU-пакет не рассчитан на
параллельные вызовы. FFmpeg декодирует любой вход в 16-кГц mono WAV; файлы
на диск не кладутся, только временный WAV на время анализа.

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
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa import QaEngine, QaOptions, report_to_dict  # noqa: E402
from stress_audio_qa.qa.segments import map_segments, segment_tokens

SERVICE_SCHEMA = "audio-qa-service/1"
MAX_BODY_BYTES = 48 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
MAX_SEGMENTS = 500
# Что реально считает этот сервис: ударение, таймкоды слов, фонетический
# контур и гласные. Статус произношения по известному тексту (ok/issues/unknown)
# — контур компактной модели, здесь его нет.
CAPABILITIES = {
    "stress": True,
    "timings": True,
    "phonetic": True,
    "vowels": True,
    "pronunciation": False,
}
LOG = logging.getLogger("qa-service")


class ClientError(Exception):
    """Ошибка запроса: статус и машинный код для JSON-ответа."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class Analyzer:
    """Модель + FFmpeg; ``analyze`` — единственная точка входа для HTTP."""

    def __init__(
        self,
        engine: QaEngine,
        *,
        ffmpeg: str,
        ffmpeg_timeout: float = 90.0,
        max_audio_seconds: float = 600.0,
        strip_brackets: bool = True,
    ):
        self.engine = engine
        self.ffmpeg = ffmpeg
        self.ffmpeg_timeout = ffmpeg_timeout
        self.max_audio_seconds = max_audio_seconds
        self.strip_brackets = strip_brackets
        self.lock = threading.Lock()
        self.requests = 0
        self.started = time.time()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "schema": SERVICE_SCHEMA,
            "model": {
                "path": self.engine.model_path,
                "device": self.engine.device,
                "preferForcedSpans": self.engine.options.prefer_forced_spans,
            },
            "capabilities": dict(CAPABILITIES),
            "uptimeSeconds": round(time.time() - self.started, 1),
            "requests": self.requests,
        }

    def _decode(self, payload: bytes) -> tuple[np.ndarray, int]:
        if not payload:
            raise ClientError(400, "audio_empty", "Пустое аудио.")
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            "pipe:0",
            "-t",
            f"{self.max_audio_seconds:g}",
            "-ac",
            "1",
            "-ar",
            str(self.engine.options.sample_rate),
            "-f",
            "wav",
            "pipe:1",
        ]
        try:
            completed = subprocess.run(
                command,
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.ffmpeg_timeout,
                check=False,
            )
        except FileNotFoundError as error:
            raise RuntimeError(f"FFmpeg не найден: {self.ffmpeg}") from error
        except subprocess.TimeoutExpired as error:
            raise ClientError(422, "audio_decode_timeout", "FFmpeg не успел декодировать аудио.") from error
        if completed.returncode != 0 or not completed.stdout:
            detail = completed.stderr.decode("utf-8", "replace").strip()[-500:]
            LOG.warning("ffmpeg decode failed: %s", detail)
            raise ClientError(422, "audio_decode_failed", "Не удалось декодировать аудио.")
        handle, path = tempfile.mkstemp(prefix="qa-", suffix=".wav")
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(completed.stdout)
            from stress_audio_qa import audio as audio_module

            wave, rate = audio_module.read_wav(Path(path), self.engine.options.sample_rate)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        duration = wave.size / rate if rate else 0.0
        if duration > self.max_audio_seconds + 0.05:
            raise ClientError(
                422,
                "audio_too_long",
                f"Аудио длиннее {self.max_audio_seconds:g} с: {duration:.1f} с.",
            )
        return wave, rate

    def analyze(self, request: dict[str, Any]) -> dict[str, Any]:
        audio_b64 = request.get("audioBase64")
        if not isinstance(audio_b64, str) or not audio_b64:
            raise ClientError(400, "audio_required", "Нужно поле audioBase64.")
        try:
            payload = base64.b64decode(audio_b64, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ClientError(400, "audio_base64_invalid", "audioBase64 не декодируется.") from error

        segments = self._validate_segments(request.get("segments"))
        total_chars = sum(len(item["text"]) for item in segments)
        if total_chars > MAX_TEXT_CHARS:
            raise ClientError(400, "text_too_long", f"Текст длиннее {MAX_TEXT_CHARS} знаков.")

        with self.lock:
            started = time.perf_counter()
            wave, rate = self._decode(payload)
            decode_ms = (time.perf_counter() - started) * 1000.0
            # Для анализа — размеченный текст, для смещений в исходнике — исходный.
            # Число слов обязано совпасть.
            analysis_text = "\n".join(item.get("spokenText") or item["text"] for item in segments)
            report = self.engine.analyze_wave(
                wave,
                analysis_text,
                sample_rate=rate,
                meta={"segments": len(segments), "chars": total_chars},
            )
            analyzed_ms = (time.perf_counter() - started) * 1000.0
            data = report_to_dict(report)
            self.requests += 1

        mapping = map_segments(data, segments, strip_brackets=self.strip_brackets)
        if not mapping["mappingOk"]:
            LOG.warning(
                "mapping failed: expected=%s tokens=%s segments=%s",
                mapping["expectedWords"],
                mapping["tokens"],
                len(segments),
            )
        ordered_segments = []
        for item in segments:
            info = mapping["utterances"].get(item["id"])
            ordered_segments.append({"id": item["id"], **(info or {})} if info else {"id": item["id"], "words": 0})
        LOG.info(
            "analyzed segments=%s chars=%s durationMs=%s words=%s analyzeMs=%.1f decodeMs=%.1f mappingOk=%s",
            len(segments),
            total_chars,
            data.get("audio", {}).get("durationMs"),
            mapping["expectedWords"],
            analyzed_ms,
            decode_ms,
            mapping["mappingOk"],
        )
        return {
            "schema": SERVICE_SCHEMA,
            "model": {
                "path": self.engine.model_path,
                "device": self.engine.device,
                "schema": data.get("schemaVersion"),
                "preferForcedSpans": self.engine.options.prefer_forced_spans,
            },
            "durationMs": data.get("audio", {}).get("durationMs"),
            "analyzeMs": round(analyzed_ms, 1),
            "decodeMs": round(decode_ms, 1),
            "segments": ordered_segments,
            "words": mapping["words"],
            "mapping": {
                "ok": mapping["mappingOk"],
                "expectedWords": mapping["expectedWords"],
                "tokens": mapping["tokens"],
            },
            "report": data,
        }

    @staticmethod
    def _validate_segments(value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list) or not value:
            raise ClientError(400, "segments_required", "Нужен непустой список segments.")
        if len(value) > MAX_SEGMENTS:
            raise ClientError(400, "segments_too_many", f"Больше {MAX_SEGMENTS} реплик в одном запросе.")
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for position, item in enumerate(value):
            if not isinstance(item, dict):
                raise ClientError(400, "segment_invalid", f"segments[{position}] должен быть объектом.")
            identifier = item.get("id")
            text = item.get("text")
            if not isinstance(identifier, str) or not identifier or len(identifier) > 200:
                raise ClientError(400, "segment_id_invalid", f"segments[{position}].id пуст или длиннее 200 знаков.")
            if identifier in seen:
                raise ClientError(400, "segment_id_duplicate", f"Повторяющийся id: {identifier}.")
            if not isinstance(text, str):
                raise ClientError(400, "segment_text_invalid", f"segments[{position}].text должен быть строкой.")
            spoken = item.get("spokenText")
            if spoken is not None and not isinstance(spoken, str):
                raise ClientError(400, "segment_spoken_invalid", f"segments[{position}].spokenText должен быть строкой.")
            if spoken is not None and len(segment_tokens(spoken)) != len(segment_tokens(text)):
                raise ClientError(
                    400,
                    "segment_spoken_mismatch",
                    f"segments[{position}] spokenText и text дают разное число слов.",
                )
            seen.add(identifier)
            result.append({"id": identifier, "text": text, "spokenText": spoken})
        return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "QaService/1"

    @property
    def analyzer(self) -> Analyzer:
        return self.server.analyzer  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.debug("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, code: str, message: str) -> None:
        self._send(status, {"ok": False, "error": code, "message": message})

    def do_GET(self) -> None:  # noqa: N802 - имя задано http.server
        if self.path == "/health":
            self._send(200, self.analyzer.health())
            return
        self._error(404, "not_found", "Неизвестный маршрут.")

    def do_POST(self) -> None:  # noqa: N802 - имя задано http.server
        if self.path != "/analyze":
            self._error(404, "not_found", "Неизвестный маршрут.")
            return
        length_header = self.headers.get("Content-Length")
        try:
            length = int(length_header or "")
        except ValueError:
            self._error(411, "length_required", "Нужен Content-Length.")
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._error(413, "body_too_large", f"Тело больше {MAX_BODY_BYTES} байт.")
            self.close_connection = True
            return
        raw = self.rfile.read(length)
        try:
            request = json.loads(raw.decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("not an object")
        except (UnicodeDecodeError, ValueError):
            self._error(400, "json_invalid", "Тело должно быть JSON-объектом в UTF-8.")
            return
        try:
            result = self.analyzer.analyze(request)
        except ClientError as error:
            self._error(error.status, error.code, error.message)
            return
        except Exception:  # noqa: BLE001 - сервер не должен падать от одного запроса
            LOG.exception("analyze failed")
            self._error(500, "internal_error", "Внутренняя ошибка анализа.")
            return
        self._send(200, {"ok": True, **result})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], analyzer: Analyzer):
        super().__init__(address, Handler)
        self.analyzer = analyzer


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HTTP-сервис произносительного QA")
    parser.add_argument("--model", default="models/phonoscopic-stress-v3", help="каталог экспортированной модели")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_PATH", "ffmpeg"))
    parser.add_argument("--ffmpeg-timeout", type=float, default=90.0)
    parser.add_argument("--max-audio-seconds", type=float, default=600.0)
    parser.add_argument("--keep-brackets", action="store_true", help="не вырезать […] из ожидаемого текста")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    options = QaOptions(strip_brackets=not args.keep_brackets, prefer_forced_spans=True)
    LOG.info("loading model %s on %s", args.model, args.device)
    loaded = time.perf_counter()
    engine = QaEngine.load(args.model, device=args.device, options=options)
    LOG.info("model ready in %.1f s on %s", time.perf_counter() - loaded, engine.device)
    analyzer = Analyzer(
        engine,
        ffmpeg=args.ffmpeg,
        ffmpeg_timeout=args.ffmpeg_timeout,
        max_audio_seconds=args.max_audio_seconds,
        strip_brackets=not args.keep_brackets,
    )
    server = Server((args.host, args.port), analyzer)
    stop = threading.Event()

    def shutdown(signum: int, frame: Any) -> None:
        LOG.info("signal %s: stopping", signum)
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for name in ("SIGINT", "SIGTERM"):
        try:
            signal.signal(getattr(signal, name), shutdown)
        except (AttributeError, ValueError):
            pass
    LOG.info("listening on http://%s:%s", args.host, args.port)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
