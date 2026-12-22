"""Public-corpus ASR scoring and a reference-free persistent Vosk worker."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import Iterable
import wave

from .recordings import character_error_rate
from .speech import validate_wav


def load_public_jobs(path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or len({row.get("recording_id") for row in rows}) != len(rows):
        raise ValueError("Public jobs must contain unique nonempty recording IDs")
    for row in rows:
        if any(key in row for key in ("reference_text", "reference", "text", "target", "transcription", "label")):
            raise ValueError("Reference annotations must not be passed to the ASR worker")
        if not isinstance(row.get("recording_id"), str) or not row["recording_id"].strip():
            raise ValueError("A recording ID is required")
        if not isinstance(row.get("speaker_id"), str) or not row["speaker_id"].strip():
            raise ValueError("Actual corpus speaker IDs are required")
        if row.get("split") != "test":
            raise ValueError("This benchmark expects the provider's test split")
        audio = validate_wav(row["audio_path"], sample_rate=16000, channels=1, sample_width_bytes=2)
        if audio.sha256 != row["sha256"]:
            raise ValueError("Public corpus WAV hash changed")
    return rows


def _aggregate(rows):
    chars = sum(row["characters"]["reference_units"] for row in rows)
    edits = sum(row["characters"]["edits"] for row in rows)
    return {"recordings": len(rows), "reference_characters": chars, "edits": edits,
            "substitutions": sum(row["characters"]["substitutions"] for row in rows),
            "deletions": sum(row["characters"]["deletions"] for row in rows),
            "insertions": sum(row["characters"]["insertions"] for row in rows),
            "cer": edits / chars if chars else None}


def score_public_corpus(jobs: list[dict], references: Iterable[dict], transcripts: Iterable[dict],
                        *, bootstrap_repeats=2000, seed=20261027) -> dict:
    """Only this post-decoding function accepts reference text.

    Failure-as-empty CER retains all recordings in the main denominator;
    completed-only CER is separately labeled. Empty successful decodes are
    scored as deletions, never silently excluded.
    """
    refs, decoded = {}, {}
    for row in references:
        identifier = row["recording_id"]
        if identifier in refs or not isinstance(row.get("reference_text"), str) or not row["reference_text"].strip():
            raise ValueError("References require unique IDs and nonempty corpus text")
        refs[identifier] = row
    for row in transcripts:
        identifier = row["recording_id"]
        if identifier in decoded:
            raise ValueError("Duplicate decoded recording ID")
        decoded[identifier] = row
    identifiers = {row["recording_id"] for row in jobs}
    if len(identifiers) != len(jobs) or set(refs) != identifiers or not set(decoded) <= identifiers:
        raise ValueError("Job/reference/transcript IDs do not align")
    details = []
    for job in jobs:
        identifier = job["recording_id"]
        result = decoded.get(identifier, {"status": "error", "error": "missing_worker_output"})
        if result["status"] not in ("ok", "error"):
            raise ValueError("Invalid decoder status")
        ok = result["status"] == "ok"
        if ok and (result.get("sha256") != job["sha256"] or not isinstance(result.get("text"), str)):
            raise ValueError("Decoded WAV hash or text does not match public job")
        hypothesis = result["text"] if ok else ""
        reference = refs[identifier]["reference_text"]
        details.append({"recording_id": identifier, "speaker_id": job["speaker_id"],
                        "status": result["status"], "error": result.get("error"),
                        "empty_transcript": ok and not hypothesis.strip(),
                        "reference_text": reference, "text": hypothesis,
                        "characters": character_error_rate(reference, hypothesis)})
    by_speaker = defaultdict(list)
    for row in details:
        by_speaker[row["speaker_id"]].append(row)
    speakers = {identifier: _aggregate(rows) for identifier, rows in sorted(by_speaker.items())}
    if isinstance(bootstrap_repeats, bool) or not isinstance(bootstrap_repeats, int) or bootstrap_repeats < 0:
        raise ValueError("Bootstrap repeats must be a nonnegative integer")
    intervals = None
    if len(speakers) >= 2 and bootstrap_repeats:
        rng, keys, draws = random.Random(seed), sorted(speakers), []
        for _ in range(bootstrap_repeats):
            selected = [speakers[rng.choice(keys)] for _ in keys]
            chars = sum(row["reference_characters"] for row in selected)
            draws.append(sum(row["edits"] for row in selected) / chars)
        draws.sort()
        intervals = {"lower": draws[int(.025 * (len(draws) - 1))],
                     "upper": draws[int(.975 * (len(draws) - 1))], "repeats": bootstrap_repeats,
                     "seed": seed, "unit": "whole_speaker_resampling",
                     "scope": "Conditional uncertainty within this selected corpus subset; not a population or robot-performance guarantee"}
    return {"overall_failure_as_empty": _aggregate(details),
            "completed_decodes_only": _aggregate([row for row in details if row["status"] == "ok"]),
            "decode_errors": sum(row["status"] == "error" for row in details),
            "empty_completed_decodes": sum(row["empty_transcript"] for row in details),
            "speaker_count": len(speakers), "by_speaker": speakers,
            "speaker_cluster_bootstrap_95_percent": intervals, "details": details,
            "normalization": "NFKC + lowercase + remove whitespace and Unicode punctuation",
            "reference_status": "provider_corpus_annotations_not_independently_reverified",
            "semantic_task_success": None, "physical_robot_success": None}


def run_worker(model_dir, public_jobs_path):
    """Load a local model once. No private-reference path is accepted."""
    import importlib.metadata
    import os
    import vosk
    jobs = load_public_jobs(public_jobs_path)
    model_path = Path(model_dir).resolve()
    if not (model_path / "am/final.mdl").is_file():
        raise ValueError("Local Chinese model is missing")
    os.chdir(model_path.parent)
    vosk.SetLogLevel(-1)
    started = perf_counter()
    model = vosk.Model(model_path.name)
    print(json.dumps({"kind": "worker_ready", "model_load_seconds": perf_counter() - started,
                      "package_version": importlib.metadata.version("vosk"),
                      "reference_annotations_read": False}), flush=True)
    for job in jobs:
        began = perf_counter()
        row = {"kind": "transcript", "recording_id": job["recording_id"]}
        try:
            metadata = validate_wav(job["audio_path"], sample_rate=16000, channels=1, sample_width_bytes=2)
            if metadata.sha256 != job["sha256"]:
                raise ValueError("WAV changed after the job list was frozen")
            parts = []
            with wave.open(metadata.path, "rb") as audio:
                recognizer = vosk.KaldiRecognizer(model, 16000)
                recognizer.SetWords(True)
                while chunk := audio.readframes(4000):
                    if recognizer.AcceptWaveform(chunk):
                        parts.append(json.loads(recognizer.Result()).get("text", ""))
                parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
            row.update(status="ok", text=" ".join(part for part in parts if part),
                       sha256=metadata.sha256, acoustic_confidence=None)
        except (ValueError, OSError, RuntimeError) as error:
            row.update(status="error", error=str(error))
        row["decode_seconds"] = perf_counter() - began
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--public-jobs", required=True)
    args = parser.parse_args()
    run_worker(args.model_dir, args.public_jobs)
