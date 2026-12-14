"""Тесты HTTP-сервиса полного QA: health, analyze, лимиты и ошибки.

Модель подменяется ``FakeModel`` из ``test_qa_engine``, декод аудио — синтетической
волной: сервис проверяется как контракт, без весов и FFmpeg.
"""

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
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.qa import QaEngine, QaOptions  # noqa: E402
from test_qa_engine import FakeModel, heads  # noqa: E402

SPEC = importlib.util.spec_from_file_location("qa_service", PROJECT_ROOT / "tools" / "qa_service.py")
service = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(service)


class FakeEngine:
    """Обёртка над ``QaEngine`` с ``FakeModel``: ``analyze_wave`` строит постериоры слова «привет»."""

    model_path = "models/fake"
    device = "cpu"

    def __init__(self) -> None:
        self.options = QaOptions(prefer_forced_spans=True)
        self.engine = QaEngine(FakeModel(), self.options)

    def analyze_wave(self, wave, text, sample_rate=16_000, meta=None):
        phone_lp, letter_lp = heads(["п", "р", "и", "в", "е\u0301", "т"], ["p", "r", "i", "v", "e\u0301", "t"])
        return self.engine.analyze_log_probs(
            phone_lp, letter_lp, letter_lp.shape[0] * 20.0, text, sample_rate=sample_rate, meta=meta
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


def synthetic_decode(self, payload):
    return np.zeros(1600, dtype=np.float32), 16_000


def audio_field() -> str:
    return base64.b64encode(b"fake-audio").decode("ascii")


class ServiceTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(service.Analyzer, "_decode", synthetic_decode)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.analyzer = service.Analyzer(FakeEngine(), ffmpeg="ffmpeg")
        self.server = service.Server(("127.0.0.1", 0), self.analyzer)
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

    def test_health_reports_model_and_capabilities(self):
        status, body = request(self.base + "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["schema"], "audio-qa-service/1")
        self.assertEqual(body["model"], {"path": "models/fake", "device": "cpu", "preferForcedSpans": True})
        self.assertEqual(
            body["capabilities"],
            {"stress": True, "timings": True, "phonetic": True, "vowels": True, "pronunciation": False},
        )
        self.assertEqual(body["requests"], 0)

    def test_analyze_returns_envelope_with_mapping(self):
        status, body = self.analyze({
            "audioBase64": audio_field(),
            "segments": [{"id": "u1", "text": "Приве́т"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["schema"], "audio-qa-service/1")
        self.assertEqual(
            body["model"],
            {"path": "models/fake", "device": "cpu", "schema": "audio-qa/1", "preferForcedSpans": True},
        )
        self.assertGreater(body["durationMs"], 0)
        self.assertEqual(body["mapping"], {"ok": True, "expectedWords": 1, "tokens": 1})
        self.assertEqual([segment["id"] for segment in body["segments"]], ["u1"])
        self.assertEqual(len(body["words"]), 1)
        self.assertEqual(body["report"]["summary"]["overall"], "PASS")
        self.assertEqual(body["report"]["schemaVersion"], "audio-qa/1")
        self.assertGreaterEqual(body["analyzeMs"], body["decodeMs"])

    def test_requests_are_counted(self):
        self.analyze({"audioBase64": audio_field(), "segments": [{"id": "u1", "text": "Приве́т"}]})
        _, body = request(self.base + "/health")
        self.assertEqual(body["requests"], 1)

    def test_audio_is_required(self):
        status, body = self.analyze({"segments": [{"id": "u1", "text": "Приве́т"}]})
        self.assertEqual((status, body["error"], body["ok"]), (400, "audio_required", False))

    def test_invalid_base64_is_400(self):
        status, body = self.analyze({"audioBase64": "***", "segments": [{"id": "u1", "text": "Приве́т"}]})
        self.assertEqual((status, body["error"]), (400, "audio_base64_invalid"))

    def test_segments_are_required(self):
        for segments in (None, [], "u1"):
            with self.subTest(segments=segments):
                status, body = self.analyze({"audioBase64": audio_field(), "segments": segments})
                self.assertEqual((status, body["error"]), (400, "segments_required"))

    def test_duplicate_segment_id_is_400(self):
        status, body = self.analyze({
            "audioBase64": audio_field(),
            "segments": [{"id": "u1", "text": "Приве́т"}, {"id": "u1", "text": "Мир"}],
        })
        self.assertEqual((status, body["error"]), (400, "segment_id_duplicate"))

    def test_spoken_text_must_keep_word_count(self):
        status, body = self.analyze({
            "audioBase64": audio_field(),
            "segments": [{"id": "u1", "text": "Приве́т мир", "spokenText": "Приве́т"}],
        })
        self.assertEqual((status, body["error"]), (400, "segment_spoken_mismatch"))

    def test_empty_segment_text_is_accepted_as_string(self):
        status, body = self.analyze({"audioBase64": audio_field(), "segments": [{"id": "u1", "text": 5}]})
        self.assertEqual((status, body["error"]), (400, "segment_text_invalid"))

    def test_unknown_route_is_404(self):
        status, body = request(self.base + "/nope")
        self.assertEqual((status, body["error"]), (404, "not_found"))
        status, body = self.analyze({})
        self.assertEqual(status, 400)

    def test_body_too_large_is_413(self):
        old = service.MAX_BODY_BYTES
        service.MAX_BODY_BYTES = 64
        try:
            response = raw_request(
                self.server.server_address[1],
                b"POST /analyze HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9999\r\n\r\n",
            )
        finally:
            service.MAX_BODY_BYTES = old
        self.assertIn("413", response)

    def test_missing_content_length_is_411(self):
        response = raw_request(
            self.server.server_address[1],
            b"POST /analyze HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        self.assertIn("411", response)

    def test_invalid_json_is_400(self):
        status, body = request(self.base + "/analyze", method="POST", data=b"{not json")
        self.assertEqual((status, body["error"]), (400, "json_invalid"))


if __name__ == "__main__":
    unittest.main()
