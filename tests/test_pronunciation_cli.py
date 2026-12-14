"""Тесты CLI: режимы, коды возврата и JSONL-протокол."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SPEC = importlib.util.spec_from_file_location("pronunciation_qa_cli", PROJECT_ROOT / "tools" / "pronunciation_qa.py")
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


def report(status: str, *, issues: list[dict] | None = None) -> dict:
    return {
        "schemaVersion": "pronunciation-qa/1",
        "verdict": {
            "status": status,
            "pronunciation": "issues" if status == "issues" else "ok",
            "completeness": "ok",
            "stress": "ok",
            "calibrated": False,
            "reason": "aligned",
        },
        "counts": {"expectedWords": 1, "expectedPhones": 2},
        "issues": issues or [],
    }


class FakeAnalysis:
    def __init__(self, value: dict) -> None:
        self.report = value
        self.raw_path = None

    def raw_npz(self, path) -> Path:
        self.raw_path = Path(path)
        return self.raw_path


class FakeQa:
    load_ms = 4.0

    def __init__(self, values) -> None:
        self.values = list(values)
        self.calls = []

    def analyze_file(self, audio, text, **kwargs):
        self.calls.append((audio, text, kwargs))
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        value = dict(value)
        value["id"] = kwargs.get("item_id")
        return FakeAnalysis(value)


class CliTests(unittest.TestCase):
    def run_cli(self, argv, values, stdin_text=""):
        qa = FakeQa(values)
        captured = {}

        def factory(options):
            captured["options"] = options
            return qa

        out, err = io.StringIO(), io.StringIO()
        with patch.object(cli, "validate_report", return_value=[]):
            code = cli.main(
                argv, stdin=io.StringIO(stdin_text), stdout=out, stderr=err,
                qa_factory=factory,
            )
        return code, out.getvalue(), err.getvalue(), qa, captured.get("options")

    def test_single_ok(self) -> None:
        code, out, err, qa, _ = self.run_cli(
            ["--audio", "a.wav", "--text", "ба", "--id", "x"],
            [report("ok")],
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["verdict"]["status"], "ok")
        self.assertIn("status=ok", err)
        self.assertEqual(qa.calls[0][0], "a.wav")
        self.assertEqual(qa.calls[0][2]["item_id"], "x")

    def test_single_issues_and_allow(self) -> None:
        code, _, _, _, _ = self.run_cli(["--audio", "a.wav", "--text", "ба"], [report("issues")])
        self.assertEqual(code, 4)
        code, _, _, _, _ = self.run_cli(
            ["--audio", "a.wav", "--text", "ба", "--allow-issues"], [report("issues")],
        )
        self.assertEqual(code, 0)

    def test_single_unknown(self) -> None:
        code, _, _, _, _ = self.run_cli(["--audio", "a.wav", "--text", "ба"], [report("unknown")])
        self.assertEqual(code, 3)

    def test_single_error(self) -> None:
        code, out, err, _, _ = self.run_cli(
            ["--audio", "a.wav", "--text", "ба"], [FileNotFoundError("нет файла")],
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("нет файла", err)

    def test_usage_errors(self) -> None:
        self.assertEqual(cli.main([]), 2)
        self.assertEqual(cli.main(["--audio", "a.wav"]), 2)
        self.assertEqual(cli.main(["--manifest", "x.jsonl", "--audio", "a.wav", "--text", "ба"]), 2)
        self.assertEqual(cli.main(["--serve", "--manifest", "x.jsonl"]), 2)
        self.assertEqual(cli.main(["--serve", "--raw-npz", "x.npz"]), 2)

    def test_single_out_file_and_raw(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            npz = Path(directory) / "raw.npz"
            value = report("ok")
            qa = FakeQa([value])
            with patch.object(cli, "validate_report", return_value=[]):
                code = cli.main(
                    ["--audio", "a.wav", "--text", "ба", "--out", str(target), "--raw-npz", str(npz)],
                    stdin=io.StringIO(), stdout=io.StringIO(), stderr=io.StringIO(),
                    qa_factory=lambda options: qa,
                )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["verdict"]["status"], "ok")
            self.assertTrue(qa.calls)

    def test_stress_passthrough(self) -> None:
        _, _, _, qa, _ = self.run_cli(
            ["--audio", "a.wav", "--text", "баба", "--stress", "[1]"], [report("ok")],
        )
        self.assertEqual(qa.calls[0][2]["stress"], [1])

    def test_manifest_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "items.json"
            manifest.write_text(json.dumps({"items": [
                {"id": "a", "audio": "a.wav", "text": "ба"},
                {"id": "b", "audio": "b.wav", "text": "ба"},
            ]}, ensure_ascii=False), encoding="utf-8")
            code, out, err, _, _ = self.run_cli(
                ["--manifest", str(manifest)], [report("ok"), FileNotFoundError("нет b")],
            )
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        self.assertEqual(lines[0]["id"], "a")
        self.assertEqual(lines[1]["id"], "b")
        self.assertIn("error", lines[1])
        self.assertIn("errors=1", err)

    def test_manifest_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "items.jsonl"
            manifest.write_text(
                json.dumps({"id": "a", "audio": "a.wav", "text": "ба"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            code, out, _, _, _ = self.run_cli(["--manifest", str(manifest)], [report("ok")])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["id"], "a")

    def test_serve(self) -> None:
        stdin_text = "\n".join([
            json.dumps({"id": "a", "audio": "a.wav", "text": "ба"}),
            "{плохой json",
            json.dumps({"id": "b", "audio": "b.wav", "text": "ба"}),
        ]) + "\n"
        code, out, err, qa, _ = self.run_cli(
            ["--serve"], [report("ok"), report("issues")], stdin_text=stdin_text,
        )
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["id"], "a")
        self.assertIn("error", lines[1])
        self.assertEqual(lines[2]["id"], "b")
        self.assertIn("serve завершён", err)
        self.assertEqual(len(qa.calls), 2)


if __name__ == "__main__":
    unittest.main()
