from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from embodied_voice.speech import (
    AudioValidationError,
    FunASRLocalRecognizer,
    SpeechRecognitionError,
    parse_funasr_output,
    validate_wav,
)
import embodied_voice.speech as speech_module


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.audio = self.root / "recording.wav"
        self.write_audio(self.audio)
        self.model = self.root / "local_model"
        self.model.mkdir()
        (self.model / "config.yaml").write_text("model: test_stub\n", encoding="utf-8")
        (self.model / "model.pt").write_bytes(b"TEST STUB, NOT A REAL MODEL")

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_audio(path, rate=16000, channels=1, frames=1600):
        with wave.open(str(path), "wb") as recording:
            recording.setnchannels(channels)
            recording.setsampwidth(2)
            recording.setframerate(rate)
            recording.writeframes(struct.pack("<h", 1000) * frames * channels)

    def test_real_pcm_metadata_and_hash_are_repeatable(self):
        audio = validate_wav(self.audio)
        self.assertEqual((audio.sample_rate, audio.channels, audio.sample_width_bytes), (16000, 1, 2))
        self.assertAlmostEqual(audio.duration_seconds, 0.1)
        self.assertEqual(audio.frames, 1600)
        self.assertEqual(audio.sha256, validate_wav(self.audio).sha256)

    def test_invalid_empty_and_truncated_wav_rejected(self):
        invalid = self.root / "invalid.wav"
        invalid.write_text("not audio", encoding="utf-8")
        with self.assertRaises(AudioValidationError):
            validate_wav(invalid)
        empty = self.root / "empty.wav"
        self.write_audio(empty, frames=0)
        with self.assertRaises(AudioValidationError):
            validate_wav(empty)
        self.audio.write_bytes(self.audio.read_bytes()[:-6])
        with self.assertRaisesRegex(AudioValidationError, "truncated"):
            validate_wav(self.audio)

    def test_format_mismatch_is_not_silently_relabelled(self):
        self.write_audio(self.audio, rate=8000, channels=2)
        with self.assertRaisesRegex(AudioValidationError, "sample rate"):
            validate_wav(self.audio, sample_rate=16000)
        with self.assertRaisesRegex(AudioValidationError, "channel count"):
            validate_wav(self.audio, channels=1)
        with self.assertRaises(AudioValidationError):
            validate_wav(self.audio, max_duration_seconds=0.05)

    def test_payload_does_not_invent_confidence_or_nbest(self):
        transcript = parse_funasr_output(
            [{"text": " 放到右边 ", "score": -0.1, "confidence": 0.99, "timestamp": [[0, 100]]}],
            audio=validate_wav(self.audio), model="test_stub",
        )
        self.assertEqual(transcript.text, "放到右边")
        self.assertIsNone(transcript.acoustic_confidence)
        self.assertNotIn("nbest", transcript.to_dict())
        json.dumps(transcript.to_dict(), ensure_ascii=False)

    def test_payload_requires_one_nonempty_transcript(self):
        for payload in ([], {}, [{"text": ""}], [{"text": "a"}, {"text": "b"}], [{"text": 12}]):
            with self.subTest(payload=payload), self.assertRaises(SpeechRecognitionError):
                parse_funasr_output(payload, audio=validate_wav(self.audio), model="test_stub")

    def test_constructor_checks_local_snapshot_without_importing_backend(self):
        with patch.dict(sys.modules, {"funasr": None}):
            recognizer = FunASRLocalRecognizer(self.model)
        self.assertEqual(recognizer.model_dir, self.model.resolve())
        with self.assertRaises(SpeechRecognitionError):
            FunASRLocalRecognizer("nonexistent-hub-alias")
        (self.model / "model.pt").unlink()
        with self.assertRaisesRegex(SpeechRecognitionError, "model.pt"):
            FunASRLocalRecognizer(self.model)

    def test_transcription_calls_explicit_worker_and_preserves_missing_score(self):
        result = subprocess.CompletedProcess([], 0, json.dumps({"ok": True, "text": "右上角", "model_version": "test"}), "")
        with patch("embodied_voice.speech.subprocess.run", return_value=result) as run:
            transcript = FunASRLocalRecognizer(self.model).transcribe(self.audio)
        command = run.call_args.args[0]
        self.assertEqual(command[1:4], ["-m", "embodied_voice.speech", "--local-worker"])
        self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(transcript.text, "右上角")
        self.assertIsNone(transcript.acoustic_confidence)

    def test_missing_dependency_and_timeout_do_not_fall_back_to_fixture(self):
        result = subprocess.CompletedProcess([], 2, json.dumps({"ok": False, "error": "FunASR is not installed"}), "")
        with patch("embodied_voice.speech.subprocess.run", return_value=result):
            with self.assertRaisesRegex(SpeechRecognitionError, "not installed"):
                FunASRLocalRecognizer(self.model).transcribe(self.audio)
        with patch("embodied_voice.speech.subprocess.run", side_effect=subprocess.TimeoutExpired("test", 1)):
            with self.assertRaisesRegex(SpeechRecognitionError, "timed out"):
                FunASRLocalRecognizer(self.model).transcribe(self.audio)

    def test_worker_network_guard_blocks_before_dns_in_a_child_only(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(speech_module.__file__).resolve().parents[1])
        script = (
            "from embodied_voice.speech import _block_worker_network\n"
            "import socket\n"
            "_block_worker_network()\n"
            "try:\n"
            "    socket.getaddrinfo('example.invalid', 443)\n"
            "except OSError as exc:\n"
            "    print(str(exc))\n"
            "else:\n"
            "    raise SystemExit(3)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], env=environment, capture_output=True,
            text=True, timeout=10, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("blocks networking", result.stdout)


if __name__ == "__main__":
    unittest.main()
