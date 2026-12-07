from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.policy import (  # noqa: E402
    VerdictPolicy,
    apply_policy,
    calibrate_policy,
    policy_from_report,
    uncalibrated_policy,
    wilson_upper_bound,
)
from stress_audio_qa.verdict import Verdict  # noqa: E402


class CalibratePolicyTest(unittest.TestCase):
    """Калибровка порога по запасам ударения дообученной модели на словах ровно с двумя гласными."""

    # 43 слова: 37 верных с запасом ≥ 2,0; 2 неверных с запасом 1,55–1,65; 3 неверных и 1 верный с мелким (0,1–0,4)
    SAMPLES = [(2.0 + index / 100, 0) for index in range(36)] + [(-2.5, 1), (1.55, 1), (-1.65, 0), (0.1, 1), (0.2, 1), (0.3, 1), (0.4, 0)]

    def test_smallest_threshold_with_proven_risk(self):
        calibration = calibrate_policy(self.SAMPLES, risk_limit=0.1)
        self.assertEqual((calibration.policy.threshold, calibration.policy.calibrated), (1.65, True))  # меньший порог оставляет ошибку без запаса на доказательство
        self.assertEqual((calibration.decisions, calibration.errors, calibration.coverage), (37, 0, 37 / 43))
        self.assertLessEqual(calibration.risk_wilson_high, 0.1)
        self.assertEqual(calibration.policy.check(1.7, 0), Verdict.PASS)
        self.assertEqual(calibration.policy.check(1.6, 0), Verdict.UNKNOWN)  # внутри порога — отказ

    def test_without_proof_the_policy_stays_unknown_first(self):
        calibration = calibrate_policy([(0.5, 0), (0.6, 1)], risk_limit=0.1)
        self.assertFalse(calibration.policy.calibrated)
        self.assertEqual(calibration.policy.check(100.0, 0), Verdict.UNKNOWN)
        self.assertEqual((calibration.decisions, calibration.errors, calibration.coverage, calibration.risk_wilson_high), (0, 0, 0.0, None))
        empty = calibrate_policy([], risk_limit=0.1)
        self.assertFalse(empty.policy.calibrated)

    def test_apply_policy_counts_held_out_outcomes(self):
        policy = VerdictPolicy(threshold=1.0, calibrated=True, source="test")
        samples = [(2.0, 0), (-2.0, 0), (0.5, 1), (3.0, 1)]
        self.assertEqual(
            apply_policy(samples, policy),
            {"words": 4, "decisions": 3, "errors": 2, "coverage": 0.75, "risk": 2 / 3, "risk_wilson_high": wilson_upper_bound(2, 3)},
        )
        self.assertEqual(apply_policy([(0.5, 1)], policy), {"words": 1, "decisions": 0, "errors": 0, "coverage": 0.0, "risk": None, "risk_wilson_high": None})


class PolicyTest(unittest.TestCase):
    def test_uncalibrated_policy_always_unknown(self):
        policy = uncalibrated_policy()
        self.assertFalse(policy.calibrated)
        for score in (0.0, 1.0, -1.0, 1e6, -1e6, math.nan, math.inf):
            for expected in (0, 1):
                self.assertEqual(policy.check(score, expected), Verdict.UNKNOWN)

    def test_finite_policy_delegates_to_stress_verdict(self):
        policy = VerdictPolicy(threshold=0.5, calibrated=True, source="test")
        self.assertEqual(policy.check(1.0, 0), Verdict.PASS)
        self.assertEqual(policy.check(1.0, 1), Verdict.FAIL)
        self.assertEqual(policy.check(0.2, 0), Verdict.UNKNOWN)

    def test_policy_from_infinite_report_is_uncalibrated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps({"selection": {"selected_threshold": math.inf}}), encoding="utf-8")
            policy = policy_from_report(path)
        self.assertFalse(policy.calibrated)
        self.assertEqual(policy.check(100.0, 0), Verdict.UNKNOWN)

    def test_policy_from_finite_report(self):
        payload = {
            "risk_limit_on_calibration": 0.1,
            "selection": {
                "selected_threshold": 0.25,
                "calibration_at_selected_threshold": {"decisions": 100, "errors": 2},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            policy = policy_from_report(path)
        self.assertTrue(policy.calibrated)
        self.assertEqual(policy.check(1.0, 0), Verdict.PASS)

    def test_single_correct_decision_does_not_calibrate(self):
        payload = {
            "risk_limit_on_calibration": 0.1,
            "selection": {
                "selected_threshold": 1.9,
                "calibration_at_selected_threshold": {"decisions": 1, "errors": 0},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            policy = policy_from_report(path)
        self.assertFalse(policy.calibrated)
        self.assertEqual(policy.check(100.0, 0), Verdict.UNKNOWN)

    def test_finite_threshold_without_metrics_is_uncalibrated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps({"selection": {"selected_threshold": 0.25}}), encoding="utf-8")
            policy = policy_from_report(path)
        self.assertFalse(policy.calibrated)

    def test_wilson_upper_bound(self):
        self.assertGreater(wilson_upper_bound(0, 1), 0.5)
        self.assertLess(wilson_upper_bound(0, 35), 0.1)
        self.assertGreater(wilson_upper_bound(0, 30), 0.1)
        self.assertLess(wilson_upper_bound(2, 100), 0.1)
        self.assertGreater(wilson_upper_bound(20, 100), 0.1)
        with self.assertRaises(ValueError):
            wilson_upper_bound(0, 0)

    def test_missing_selection_is_uncalibrated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text("{}", encoding="utf-8")
            policy = policy_from_report(path)
        self.assertFalse(policy.calibrated)


if __name__ == "__main__":
    unittest.main()
