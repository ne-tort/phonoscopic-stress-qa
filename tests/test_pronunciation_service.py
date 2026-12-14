"""Тесты HTTP-сервиса лёгкого QA: health, analyze, лимиты и ошибки."""

from __future__ import annotations

import base64
import importlib.util
import json
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.pronunciation import engine as engine_module  # noqa: E402
from stress_audio_qa.pronunciation.engine import Analysis, Timings  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "pronunciation_service", PROJECT_ROOT / "tools" / "pronunciation_service.py"
)
service = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(service)


def word(index, text, start, end, *, correct=True, severity=None, expected=0, observed=0):
    return {
        "index": index,
        "text": text,
        "status": "ok",
        "startMs": start,
        "endMs": end,
        "stressExpectedVowel": expected,
        "stressObservedVowel": observed,
        "stressCorrect": correct,
        "stressSeverity": severity,
        "stressScore": 0.9,
    }


REPORT = {
    "schemaVersion": "pronunciation-qa/1",
    "model": {"name": "m10-ft-token", "device": "cpu"},
    "audio": {"durationMs": 2000.0},
    "words": [
        word(0, "привет", 0.0, 500.0),
        word(1, "мир", 520.0, 900.0, correct=False, severity="error", observed=1),
    ],
}


class FakeQa:
    # Как у движка в блочном режиме: своего предела нет, действует лимит сервиса.
    max_audio_seconds = None

    def __init__(self, report=None, error=None):
        self.report = report or REPORT
        self.error = error
        self.calls = []

    def analyze_file(self, audio, text, **kwargs):
        self.calls.append((str(audio), text, kwargs))
        if self.error is not None:
            raise self.error
        return Analysis(
            report=self.report,
            mobile={},
            timings=Timings(decode_ms=3.0, mel_ms=1.0, model_ms=10.0, post_ms=1.0),
            warnings=[],
            free_segments=[],
        )


def request(url, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def raw_request(port, payload: bytes) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
        connection.sendall(payload)
        return connection.recv(4096).decode("utf-8", "replace")


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.qa = FakeQa()
        self.analyzer = service.Analyzer(
            self.qa,
            model_name="m10-ft-token",
            model_path="models/m10-ft-token",
            device="cpu",
            threads=2,
            max_audio_seconds=600.0,
        )
        self.server = service.create_server(self.analyzer, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def analyze(self, payload):
        return request(
            self.base + "/analyze",
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    def test_health_reports_capabilities(self):
        status, body = request(self.base + "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["schema"], "audio-qa-service/1")
        self.assertEqual(body["model"]["name"], "m10-ft-token")
        self.assertEqual(body["model"]["device"], "cpu")
        self.assertEqual(body["capabilities"],
                         {"stress": True, "timings": True, "phonetic": False,
                          "vowels": False, "pronunciation": True})

    def test_analyze_returns_mapping_and_stress(self):
        audio = base64.b64encode(b"fake-mp3").decode("ascii")
        status, body = self.analyze({
            "audioBase64": audio,
            "segments": [
                {"id": "u1", "text": "Привет, мир!"},
            ],
        })
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertTrue(body["mapping"]["ok"])
        self.assertEqual(body["mapping"]["expectedWords"], 2)
        self.assertEqual(len(body["words"]), 2)
        self.assertEqual(body["report"]["words"][1]["stress"]["verdict"], "FAIL")
        self.assertNotIn("phonetic", body["report"]["words"][0])
        self.assertNotIn("sound", body["report"]["words"][0])
        self.assertEqual(body["segments"][0]["id"], "u1")

    def test_analyze_model_matches_health(self):
        """Блок ``model`` в /analyze тот же, что в /health, и называет схему отчёта."""
        audio = base64.b64encode(b"fake-mp3").decode("ascii")
        status, body = self.analyze({
            "audioBase64": audio,
            "segments": [{"id": "u1", "text": "Привет, мир!"}],
        })
        self.assertEqual(status, 200)
        _, health = request(self.base + "/health")
        for key in ("name", "path", "device", "threads", "schema"):
            self.assertEqual(body["model"][key], health["model"][key], key)
        self.assertEqual(body["model"]["schema"], "pronunciation-qa/1")
        # Локальные пути к файлам модели остаются в report.model, не в конверте.
        self.assertFalse({"checkpoint", "config", "lexicon", "teacher"} & set(body["model"]))
        self.assertEqual(body["report"]["schemaVersion"], "pronunciation-qa/1")

    def test_device_is_what_engine_resolved(self):
        """При ``--device auto`` /health называет реальное устройство, а не «auto»."""
        self.qa.device = "cuda"
        analyzer = service.Analyzer(
            self.qa, model_name="m10-ft-token", model_path="models/m10-ft-token",
            device="auto", threads=2,
        )
        self.assertEqual(analyzer.health()["model"]["device"], "cuda")

    def test_analyze_sniffs_mp3_suffix_without_filename(self):
        # FFmpeg выбирает демуксер по суффиксу: .bin ломает MP3 с крупным ID3.
        audio = base64.b64encode(b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 32).decode("ascii")
        status, body = self.analyze({
            "audioBase64": audio,
            "segments": [{"id": "u1", "text": "Привет"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertTrue(self.qa.calls[-1][0].endswith(".mp3"), self.qa.calls[-1][0])

    def test_bad_base64_is_400(self):
        status, body = self.analyze({
            "audioBase64": "not-base64!",
            "segments": [{"id": "u1", "text": "Привет"}],
        })
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "invalid_audio")

    def test_missing_segments_is_400(self):
        status, body = self.analyze({
            "audioBase64": base64.b64encode(b"x").decode("ascii"),
            "segments": [],
        })
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "segments_required")

    def test_too_long_audio_is_422(self):
        self.analyzer.max_audio_seconds = 1.0
        status, body = self.analyze({
            "audioBase64": base64.b64encode(b"x").decode("ascii"),
            "segments": [{"id": "u1", "text": "Привет мир"}],
        })
        self.assertEqual(status, 422)
        self.assertEqual(body["error"], "audio_too_long")

    def test_engine_audio_limit_is_422_audio_too_long(self):
        """Запись длиннее таблицы позиций модели — честный предел, а не сбой анализа."""
        self.qa.max_audio_seconds = 80.0
        self.qa.error = engine_module.AudioTooLongError("Аудио 266.5 с длиннее предела 80 с.")
        status, body = self.analyze({
            "audioBase64": base64.b64encode(b"x").decode("ascii"),
            "segments": [{"id": "u1", "text": "Привет мир"}],
        })
        self.assertEqual(status, 422)
        self.assertEqual(body["error"], "audio_too_long")
        self.assertIn("80 с", body["message"])

    def test_other_engine_errors_stay_analysis_failed(self):
        self.qa.error = ValueError("mel должен быть непустым [frames, mels]")
        status, body = self.analyze({
            "audioBase64": base64.b64encode(b"x").decode("ascii"),
            "segments": [{"id": "u1", "text": "Привет мир"}],
        })
        self.assertEqual(status, 422)
        self.assertEqual(body["error"], "analysis_failed")

    def test_effective_limit_is_the_smaller_one(self):
        """/health называет предел, который реально сработает: меньший из двух."""
        self.assertEqual(self.analyzer.health()["limits"], {"maxAudioSeconds": 600.0})
        self.qa.max_audio_seconds = 80.0
        for configured, expected in ((600.0, 80.0), (30.0, 30.0)):
            analyzer = service.Analyzer(
                self.qa, model_name="m10-ft-token", model_path="models/m10-ft-token",
                device="cpu", threads=2, max_audio_seconds=configured,
            )
            self.assertEqual(analyzer.health()["limits"], {"maxAudioSeconds": expected}, configured)

    def test_body_over_limit_is_413(self):
        old = service.MAX_BODY_BYTES
        service.MAX_BODY_BYTES = 16
        try:
            status, body = self.analyze({
                "audioBase64": base64.b64encode(b"x" * 100).decode("ascii"),
                "segments": [{"id": "u1", "text": "Привет"}],
            })
        finally:
            service.MAX_BODY_BYTES = old
        self.assertEqual(status, 413)
        self.assertEqual(body["error"], "body_too_large")

    def test_missing_content_length_is_411(self):
        response = raw_request(
            self.server.server_address[1],
            b"POST /analyze HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        self.assertIn("411", response)


if __name__ == "__main__":
    unittest.main()
