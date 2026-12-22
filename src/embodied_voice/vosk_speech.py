"""Actual CPU Vosk transcription in a separate optional Python environment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import wave

from .speech import SpeechRecognitionError, Transcript, validate_wav

ROOT = Path(__file__).resolve().parents[2]


class VoskLocalRecognizer:
    def __init__(self, model_dir=None, *, python_executable=None, timeout_seconds=120):
        self.model = Path(model_dir or ROOT / "models/vosk-model-small-cn-0.22").resolve()
        self.python = Path(python_executable or ROOT / ".venv-asr" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")).resolve()
        if not (self.model / "am/final.mdl").is_file():
            raise SpeechRecognitionError("本地Vosk模型未准备，请先运行tools/prepare_local_asr.py")
        if not self.python.is_file():
            raise SpeechRecognitionError("本地ASR独立Python环境不存在")
        if not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= 600:
            raise ValueError("ASR timeout must be between 0 and 600 seconds")
        self.timeout = timeout_seconds

    def transcribe(self, wav_path) -> Transcript:
        audio = validate_wav(wav_path, sample_rate=16000, channels=1, sample_width_bytes=2)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        environment["PYTHONIOENCODING"] = "utf-8"
        try:
            result = subprocess.run([str(self.python), "-m", "embodied_voice.vosk_speech", "--worker", str(self.model), audio.path],
                                    capture_output=True, text=True, encoding="utf-8", timeout=self.timeout, env=environment)
        except subprocess.TimeoutExpired as error:
            raise SpeechRecognitionError("Vosk识别超时，未返回演示文本") from error
        if result.returncode:
            raise SpeechRecognitionError("Vosk worker failed: " + result.stderr[-1600:])
        try:
            payload = json.loads(result.stdout)
            text = payload["text"]
            if not isinstance(text, str) or not text.strip():
                raise SpeechRecognitionError("Vosk未识别到有效文本")
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise SpeechRecognitionError("Vosk worker returned invalid JSON") from error
        return Transcript(text.strip(), "vosk_local", str(self.model), "actual_wav_decode_source_type_declared_in_corpus",
                          audio, acoustic_confidence=None, model_version=payload.get("package_version"))


def worker(model_dir, wav_path) -> dict:
    from importlib.metadata import version
    from vosk import KaldiRecognizer, Model, SetLogLevel
    SetLogLevel(-1)
    model_dir, wav_path = Path(model_dir).resolve(), Path(wav_path).resolve()
    validate_wav(wav_path, sample_rate=16000, channels=1, sample_width_bytes=2)
    # Relative ASCII model names also work with native runtimes on Unicode Windows paths.
    os.chdir(model_dir.parent)
    model = Model(model_dir.name)
    parts = []
    with wave.open(str(wav_path), "rb") as stream:
        recognizer = KaldiRecognizer(model, stream.getframerate())
        recognizer.SetWords(True)
        for data in iter(lambda: stream.readframes(4000), b""):
            if recognizer.AcceptWaveform(data):
                parts.append(json.loads(recognizer.Result()).get("text", ""))
        parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
    return {"text": " ".join(part for part in parts if part).strip(), "package_version": version("vosk")}


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("Use the application transcribe command")
    print(json.dumps(worker(sys.argv[2], sys.argv[3]), ensure_ascii=False))
