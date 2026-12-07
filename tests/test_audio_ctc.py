from __future__ import annotations

import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa.audio import read_wav  # noqa: E402
from stress_audio_qa.ctc import greedy_segments, transcription  # noqa: E402


class CtcTest(unittest.TestCase):
    def test_greedy_collapse_preserves_repeated_phone_after_blank(self):
        # a, a, blank, a, |, |, ə
        ids = [0, 0, 2, 0, 1, 1, 3]
        log_probs = np.full((len(ids), 4), -20.0, dtype=np.float32)
        for frame, token_id in enumerate(ids):
            log_probs[frame, token_id] = math.log(0.9)

        segments = greedy_segments(log_probs, {0: "a", 1: "|", 2: "[PAD]", 3: "ə"}, blank_id=2)

        self.assertEqual([item["token"] for item in segments], ["a", "a", "|", "ə"])
        self.assertEqual((segments[0]["start_ms"], segments[0]["end_ms"]), (0.0, 40.0))
        self.assertEqual((segments[1]["start_ms"], segments[1]["end_ms"]), (60.0, 80.0))
        self.assertEqual(transcription(segments), "aa ə")


class AudioTest(unittest.TestCase):
    def test_pcm16_mono_resampling(self):
        samples = (np.sin(np.arange(800) * 0.05) * 20_000).astype("<i2")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.wav"
            with wave.open(str(path), "wb") as target:
                target.setnchannels(1)
                target.setsampwidth(2)
                target.setframerate(8_000)
                target.writeframes(samples.tobytes())
            waveform, sample_rate = read_wav(path)

        self.assertEqual(sample_rate, 16_000)
        self.assertEqual(waveform.dtype, np.float32)
        self.assertEqual(len(waveform), 1_600)
        self.assertLessEqual(float(np.abs(waveform).max()), 1.0)


if __name__ == "__main__":
    unittest.main()
