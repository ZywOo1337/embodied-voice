"""Optional real-WAV ASR adapter with no mandatory third-party dependency.

FunASR is imported only inside the explicitly requested local-model worker.
The worker blocks Python socket networking before importing the backend; this
is an offline guard, not an operating-system security sandbox. The application
never substitutes fixtures for a missing dependency or failed recognition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Protocol
import wave


class AudioValidationError(ValueError):
    """The supplied file is not a supported complete PCM WAV recording."""


class SpeechRecognitionError(RuntimeError):
    """A requested real recognizer is unavailable or did not produce text."""


@dataclass(frozen=True)
class AudioMetadata:
    path: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_seconds: float
    sha256: str
    encoding: str = "PCM"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Transcript:
    text: str
    provider: str
    model: str
    provenance: str
    audio: AudioMetadata
    acoustic_confidence: float | None = None
    model_version: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Recognizer(Protocol):
    def transcribe(self, wav_path: str | Path) -> Transcript:
        """Transcribe an actual recording; raise on unavailable backend."""


def validate_wav(
    path: str | Path,
    *,
    sample_rate: int | None = None,
    channels: int | None = None,
    sample_width_bytes: int | None = None,
    max_duration_seconds: float = 120.0,
    max_file_bytes: int = 64 * 1024 * 1024,
) -> AudioMetadata:
    """Inspect a local PCM WAV without resampling or changing the recording.

    A non-empty container is required, but silence is valid audio. A silent
    recording may subsequently produce a no-text recognition error.
    """
    if not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
        raise ValueError("max_duration_seconds must be finite and positive")
    if not isinstance(max_file_bytes, int) or isinstance(max_file_bytes, bool) or max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be a positive integer")
    for label, value in (("sample_rate", sample_rate), ("channels", channels), ("sample_width_bytes", sample_width_bytes)):
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise ValueError(f"{label} must be a positive integer")
    try:
        audio_path = Path(path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise AudioValidationError("WAV file does not exist or cannot be resolved") from exc
    if not audio_path.is_file():
        raise AudioValidationError("WAV path must be a local file")
    file_size = audio_path.stat().st_size
    if file_size == 0 or file_size > max_file_bytes:
        raise AudioValidationError("WAV file is empty or exceeds the configured size limit")
    try:
        with wave.open(str(audio_path), "rb") as recording:
            actual_rate = recording.getframerate()
            actual_channels = recording.getnchannels()
            actual_width = recording.getsampwidth()
            frames = recording.getnframes()
            if recording.getcomptype() != "NONE":
                raise AudioValidationError("Only uncompressed PCM WAV is supported")
            if actual_rate <= 0 or actual_channels <= 0 or actual_width not in (1, 2, 3, 4) or frames <= 0:
                raise AudioValidationError("WAV must contain non-empty, valid PCM frames")
            duration = frames / actual_rate
            if duration > max_duration_seconds:
                raise AudioValidationError("WAV exceeds the configured duration limit")
            for label, expected, actual in (
                ("sample rate", sample_rate, actual_rate),
                ("channel count", channels, actual_channels),
                ("sample width", sample_width_bytes, actual_width),
            ):
                if expected is not None and expected != actual:
                    raise AudioValidationError(f"WAV {label} is {actual}, expected {expected}; resample explicitly")
            expected_bytes = frames * actual_channels * actual_width
            read_bytes = 0
            while True:
                chunk = recording.readframes(8192)
                if not chunk:
                    break
                read_bytes += len(chunk)
            if read_bytes != expected_bytes:
                raise AudioValidationError("WAV PCM data is truncated or inconsistent with its header")
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioValidationError("Cannot read a complete uncompressed PCM WAV") from exc
    digest = hashlib.sha256()
    with audio_path.open("rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(65536), b""):
            digest.update(chunk)
    return AudioMetadata(
        str(audio_path), actual_rate, actual_channels, actual_width, frames, duration, digest.hexdigest()
    )


def _payload_text(payload: object) -> str:
    """Parse the documented single-recording FunASR list-of-dicts contract."""
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise SpeechRecognitionError("FunASR must return exactly one result dictionary for this WAV")
    text = payload[0].get("text")
    if not isinstance(text, str) or not text.strip():
        raise SpeechRecognitionError("Recognizer produced no text: no speech or decoding failed")
    return text.strip()


def parse_funasr_output(
    payload: object,
    *,
    audio: AudioMetadata,
    model: str,
    model_version: str | None = None,
) -> Transcript:
    """Do not reinterpret undocumented scores or timestamps as confidence.

    This minimal FunASR path returns a top-1 transcript, not acoustic N-best.
    """
    return Transcript(
        text=_payload_text(payload),
        provider="funasr_local",
        model=model,
        provenance="real_wav_local_model",
        audio=audio,
        acoustic_confidence=None,
        model_version=model_version,
    )


def _model_directory(path: str | Path) -> Path:
    try:
        model_path = Path(path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SpeechRecognitionError("Provide an existing complete local model directory, not a hub alias") from exc
    if not model_path.is_dir():
        raise SpeechRecognitionError("Local model path must be a directory")
    # This initial adapter targets the config.yaml/model.pt FunASR snapshot
    # layout. Other model layouts must be explicitly adapted and validated.
    for name in ("config.yaml", "model.pt"):
        candidate = model_path / name
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise SpeechRecognitionError(f"Incomplete local model snapshot: missing or empty {name}")
    return model_path


class FunASRLocalRecognizer:
    """Explicit optional transcription from a complete local FunASR snapshot.

    No model is loaded at construction. The short-lived CPU worker currently
    reloads the model per call; warm/persistent inference is future integration.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width_bytes: int = 2,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model_dir = _model_directory(model_dir)
        if device != "cpu":
            raise ValueError("This initial offline adapter validates CPU inference only")
        for value in (sample_rate, channels, sample_width_bytes):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError("Audio format parameters must be positive integers")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width_bytes = sample_width_bytes
        self.timeout_seconds = timeout_seconds

    def transcribe(self, wav_path: str | Path) -> Transcript:
        audio = validate_wav(
            wav_path,
            sample_rate=self.sample_rate,
            channels=self.channels,
            sample_width_bytes=self.sample_width_bytes,
        )
        environment = os.environ.copy()
        environment.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
        source_root = str(Path(__file__).resolve().parents[1])
        environment["PYTHONPATH"] = source_root + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
        command = [sys.executable, "-m", "embodied_voice.speech", "--local-worker", str(self.model_dir), audio.path]
        try:
            result = subprocess.run(
                command, env=environment, capture_output=True, text=True, encoding="utf-8",
                timeout=self.timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SpeechRecognitionError("Local ASR worker timed out; no transcript was substituted") from exc
        except OSError as exc:
            raise SpeechRecognitionError("Could not start the local ASR worker") from exc
        try:
            response = json.loads(result.stdout)
        except (TypeError, json.JSONDecodeError) as exc:
            raise SpeechRecognitionError("Local ASR worker failed to return a valid result") from exc
        if result.returncode != 0 or not isinstance(response, dict) or response.get("ok") is not True:
            error = response.get("error", "Local ASR failed") if isinstance(response, dict) else "Local ASR failed"
            raise SpeechRecognitionError(str(error))
        return parse_funasr_output(
            [{"text": response.get("text")}], audio=audio, model=str(self.model_dir),
            model_version=response.get("model_version"),
        )


def _block_worker_network() -> None:
    """Block common Python networking only in this disposable worker process."""
    import socket

    def deny(*args: object, **kwargs: object) -> None:
        raise OSError("ASR local worker blocks networking; prepare all model assets locally")

    socket.create_connection = deny
    socket.getaddrinfo = deny
    socket.socket.connect = deny
    socket.socket.connect_ex = deny
    socket.socket.sendto = deny


def _worker_main(arguments: list[str]) -> int:
    import contextlib

    try:
        if len(arguments) != 2:
            raise SpeechRecognitionError("Local worker needs model directory and WAV path")
        model_dir = _model_directory(arguments[0])
        audio_path = Path(arguments[1]).resolve(strict=True)
        _block_worker_network()
        # Keep backend progress/logging out of the structured stdout response.
        with contextlib.redirect_stdout(sys.stderr):
            try:
                import funasr
                from funasr import AutoModel
            except ImportError as exc:
                raise SpeechRecognitionError("FunASR or a required inference dependency is not installed") from exc
            model = AutoModel(
                model=str(model_dir), device="cpu", disable_update=True,
                trust_remote_code=False, disable_pbar=True,
            )
            payload = model.generate(input=str(audio_path))
            text = _payload_text(payload)
        response = {"ok": True, "text": text, "model_version": str(getattr(funasr, "__version__", "unknown"))}
        print(json.dumps(response, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--local-worker":
        raise SystemExit(_worker_main(sys.argv[2:]))
    raise SystemExit("This module is an adapter. Use FunASRLocalRecognizer from the application.")
