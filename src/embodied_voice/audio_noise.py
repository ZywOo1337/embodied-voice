"""Deterministic PCM16 Gaussian-noise fixtures with explicit SNR provenance.

SNR uses RMS over the full waveform, including silence. A common scale is
applied to signal and noise before quantization; samples are never clipped.
Artificial Gaussian noise does not stand in for a recorded acoustic setting.
"""
from __future__ import annotations

from array import array
import hashlib
import math
from numbers import Real
from pathlib import Path
import random
import sys
import wave

from .speech import validate_wav


def _pcm(samples):
    values = list(samples)
    if not values:
        raise ValueError("PCM samples cannot be empty")
    if any(isinstance(value, bool) or not isinstance(value, Real)
           or not math.isfinite(value) or value != int(value)
           or not -32768 <= value <= 32767 for value in values):
        raise ValueError("PCM16 samples must be finite integers in [-32768,32767]")
    return [int(value) for value in values]


def mix_pcm16(samples, snr_db: float, *, seed: int):
    signal = _pcm(samples)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if isinstance(snr_db, bool) or not isinstance(snr_db, Real) or not math.isfinite(snr_db) or not -40 <= snr_db <= 80:
        raise ValueError("SNR must be finite and in [-40,80] dB")
    signal_power = math.fsum(value * value for value in signal) / len(signal)
    if not signal_power:
        raise ValueError("Cannot define SNR for a silent waveform")
    rng = random.Random(seed)
    noise = [rng.gauss(0.0, 1.0) for _ in signal]
    base_power = math.fsum(value * value for value in noise) / len(noise)
    noise_scale = math.sqrt(signal_power / (base_power * 10 ** (snr_db / 10)))
    noise = [value * noise_scale for value in noise]
    mixed = [value + added for value, added in zip(signal, noise)]
    peak = max(abs(value) for value in mixed)
    joint_scale = min(1.0, 32760.0 / peak)
    result = [round(value * joint_scale) for value in mixed]
    # Effective noise includes rounding relative to the equally scaled clean
    # signal. This measures what is present in the actual PCM output.
    effective_noise = [out - clean * joint_scale for out, clean in zip(result, signal)]
    effective_noise_power = math.fsum(value * value for value in effective_noise) / len(signal)
    achieved = 10 * math.log10(signal_power * joint_scale ** 2 / effective_noise_power)
    return result, {
        "noise_kind": "seeded_gaussian_artificial", "seed": seed,
        "snr_definition": "full_waveform_RMS_including_silence",
        "target_snr_db": float(snr_db), "achieved_snr_db_after_quantization": achieved,
        "input_signal_rms_pcm_units": math.sqrt(signal_power),
        "joint_signal_noise_scale": joint_scale,
        "output_peak_pcm_units": max(abs(value) for value in result),
        "clipped_sample_count": 0,
    }


def deterministic_seed(source_sha256: str, condition: str, seed=20261027):
    if not isinstance(source_sha256, str) or len(source_sha256) != 64 or any(char not in "0123456789abcdef" for char in source_sha256):
        raise ValueError("A lowercase SHA256 is required")
    if not isinstance(condition, str) or not condition:
        raise ValueError("Condition must be text")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    return int.from_bytes(hashlib.sha256(f"{seed}:{source_sha256}:{condition}".encode()).digest()[:8], "big")


def create_variant(source, destination, *, condition, snr_db=None, seed=20261027):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    audio = validate_wav(source, sample_rate=16000, channels=1, sample_width_bytes=2)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if snr_db is None:
        if condition != "clean":
            raise ValueError("Only the clean condition may omit SNR")
        with destination.open("xb") as output:
            output.write(source.read_bytes())
        noise = {"noise_kind": "none", "snr_definition": "full_waveform_RMS_including_silence",
                 "target_snr_db": None, "achieved_snr_db_after_quantization": None,
                 "joint_signal_noise_scale": 1.0, "clipped_sample_count": 0}
    else:
        with wave.open(str(source), "rb") as stream:
            samples = array("h", stream.readframes(stream.getnframes()))
        if sys.byteorder != "little":
            samples.byteswap()
        mixed, noise = mix_pcm16(samples, snr_db, seed=deterministic_seed(audio.sha256, condition, seed))
        output_samples = array("h", mixed)
        if sys.byteorder != "little":
            output_samples.byteswap()
        with destination.open("xb") as raw:
            with wave.open(raw, "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(output_samples.tobytes())
    variant = validate_wav(destination, sample_rate=16000, channels=1, sample_width_bytes=2)
    return {"source_sha256": audio.sha256, "variant_sha256": variant.sha256,
            "condition": condition, "audio_path": str(destination),
            "duration_seconds": variant.duration_seconds, **noise}


def inherited_provenance(record):
    if record.get("source") not in ("human", "synthetic", "unknown"):
        raise ValueError("Each original needs an explicit source declaration")
    identifier = record.get("id", record.get("recording_id"))
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Each original needs an ID")
    return {"original_recording_id": identifier, "source": record["source"],
            "source_group_id": record.get("source_group_id", record.get("group_id", identifier)),
            "split": record.get("split", "unassigned"),
            "source_authenticity_verified": False,
            "independence": "noise derivatives stay with the original recording; not independent speakers"}
