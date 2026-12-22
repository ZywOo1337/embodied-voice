from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
from types import SimpleNamespace

from embodied_voice.speech import SpeechRecognitionError
from embodied_voice.vosk_speech import VoskLocalRecognizer


class VoskAdapterTests(unittest.TestCase):
    def fixture(self, root):
        model = root / "model"
        (model / "am").mkdir(parents=True)
        (model / "am/final.mdl").write_bytes(b"test-only-not-real-weights")
        runtime = root / "python.exe"
        runtime.write_bytes(b"not-executed-test-double")
        audio = root / "audio.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\x00\x00" * 1600)
        return model, runtime, audio

    def test_missing_model_never_falls_back_to_text(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SpeechRecognitionError):
                VoskLocalRecognizer(Path(directory) / "missing")

    def test_worker_output_preserves_missing_calibrated_confidence(self):
        with tempfile.TemporaryDirectory() as directory:
            model, runtime, audio = self.fixture(Path(directory))
            recognizer = VoskLocalRecognizer(model, python_executable=runtime)
            with patch("embodied_voice.vosk_speech.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout='{"text":"蓝色 放到 右边","package_version":"test"}', stderr="")):
                transcript = recognizer.transcribe(audio)
            self.assertEqual(transcript.text, "蓝色 放到 右边")
            self.assertIsNone(transcript.acoustic_confidence)
            self.assertEqual(transcript.provider, "vosk_local")

    def test_empty_or_invalid_worker_response_is_a_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            model, runtime, audio = self.fixture(Path(directory))
            for stdout in ('{"text":""}', 'not json'):
                with self.subTest(stdout=stdout), patch("embodied_voice.vosk_speech.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=stdout, stderr="")):
                    with self.assertRaises(SpeechRecognitionError):
                        VoskLocalRecognizer(model, python_executable=runtime).transcribe(audio)


if __name__ == "__main__":
    unittest.main()
