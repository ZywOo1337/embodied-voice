"""Decode every supplied synthetic WAV and retain reviewable local evidence.

This is a mechanism smoke test, not a human-speech benchmark. No microphone,
playback, model training, network installation, or robot transport is used.
All corpus and evidence names must be new; existing evidence is never replaced.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_voice.grounding import ground_text
from embodied_voice.policy import choose
from embodied_voice.recording_cli import register_commands
from embodied_voice.recordings import attach_transcripts, evaluate_transcripts, import_recording, lint_corpus
from embodied_voice.scenarios import board_scene, sorting_scene
from embodied_voice.speech import validate_wav


OUTPUT_NAMES = {
    "transcripts": "asr_batch.synthetic.jsonl",
    "attached": "asr_attached.synthetic.jsonl",
    "evaluation": "asr_evaluation.synthetic.json",
    "lint": "corpus_lint.synthetic.json",
    "grounding": "asr_grounding_smoke.synthetic.json",
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def _prepare_inputs(manifest_path: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    records = manifest.get("records")
    if manifest.get("synthetic") is not True or not isinstance(records, list) or not records:
        raise ValueError("Smoke manifest must explicitly declare synthetic=true and contain all records")
    result, seen = [], set()
    for row in records:
        if not isinstance(row, dict) or row.get("source") != "synthetic":
            raise ValueError("Every fixture must explicitly declare source=synthetic")
        identity = row.get("id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("Fixture IDs must be non-empty and unique")
        if row.get("domain") not in ("board", "sorting"):
            raise ValueError("Fixture domain must be board or sorting")
        reference = row.get("reference_text")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Every fixture needs its exact original TTS input")
        wav = Path(row["wav_path"]).expanduser()
        if not wav.is_absolute():
            wav = manifest_path.parent / wav
        audio = validate_wav(wav, sample_rate=16000, channels=1, sample_width_bytes=2)
        seen.add(identity)
        result.append({"id": identity, "domain": row["domain"], "reference_text": reference,
                       "wav_path": audio.path, "sha256": audio.sha256})
    return result


def _grounding_smoke(corpus: Path, transcripts: Path, context: dict) -> dict:
    # Inputs here are the public manifest and actual ASR output. Reference text,
    # private annotations, and target labels are not accepted by this function.
    records = _read_jsonl(corpus / "manifest.jsonl")
    by_id = {row["recording_id"]: row for row in _read_jsonl(transcripts)}
    details, grammar_counts, decisions = [], Counter(), Counter()
    for record in records:
        rid = record["recording_id"]
        result = by_id[rid]
        detail = {"recording_id": rid, "sha256": record["sha256"], "source": record["source"],
                  "domain": record["domain"]}
        if result.get("error") is not None:
            decisions["asr_error"] += 1
            detail.update(status="asr_error", error=result["error"])
            details.append(detail)
            continue
        scene = board_scene() if record["domain"] == "board" else sorting_scene()
        public = ground_text(result["text"], scene)
        accepted = any(not candidate.intent.unknown and candidate.weight > 0 for candidate in public.candidates)
        grammar_counts["accepted" if accepted else "unknown"] += 1
        # Pass every candidate returned by the public grammar. No best-candidate
        # filtering or private target is used to help the decision.
        decision = choose(public.candidates, public.scene, public.questions, public.channels)
        decisions[decision.kind] += 1
        detail.update(status="decoded", raw_text=result["text"], normalized_text=public.transcript,
                      grammar_accepted=accepted, evidence_source=public.evidence_source,
                      candidate_count=len(public.candidates),
                      all_candidates=[asdict(candidate) for candidate in public.candidates],
                      decision=asdict(decision))
        details.append(detail)
    return {"schema_version": 1, "context": context, "total_recordings": len(records),
            "grammar_counts": {name: grammar_counts[name] for name in ("accepted", "unknown")},
            "decision_counts": {name: decisions[name] for name in ("execute", "ask", "defer", "reobserve", "asr_error")},
            "details": details, "private_targets_used": False,
            "candidate_weights_are_acoustic_confidence": False,
            "semantic_correctness_evaluated": False, "semantic_slot_accuracy": None,
            "human_evaluation_performed": False, "robot_execution_performed": False,
            "scope": "Finite grammar acceptance and policy routing counts only; not semantic accuracy or robot success"}


def run(args) -> dict:
    corpus = Path(args.corpus_dir).expanduser().absolute()
    output_dir = Path(args.output_dir).expanduser().absolute()
    manifest = Path(args.manifest).expanduser().resolve()
    if corpus.exists() or corpus.is_symlink():
        raise FileExistsError(f"Corpus already exists; choose a new --corpus-dir: {corpus}")
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"--output-dir must be a directory: {output_dir}")
    paths = {key: output_dir / name for key, name in OUTPUT_NAMES.items()}
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Evidence already exists; choose a new --output-dir: {path}")
    fixtures = _prepare_inputs(manifest)
    context = {
        "purpose": "synthetic_audio_mechanism_smoke_only",
        "source": "synthetic", "human_recordings": 0,
        "reference_kind": "exact_TTS_script_input_not_independent_human_transcription",
        "annotator_id": "synthetic_script_reference",
        "annotation_verified_meaning": "script reference declaration only; no human listening verification",
        "split": "calibration", "split_use": "mechanism_acceptance_only_no_parameter_fitting",
        "parameters_fitted_or_tuned": False,
        "fixture_manifest": str(manifest),
        "fixture_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "all_manifest_records_used": True, "fixture_count": len(fixtures),
        "microphone_used": False, "playback_used": False, "robot_connected": False,
    }
    corpus.mkdir(parents=True, exist_ok=False)
    for fixture in fixtures:
        recording_id = "tts_" + fixture["id"]
        group = "syntheticphrase_" + fixture["id"]
        import_recording(
            fixture["wav_path"], corpus, recording_id=recording_id,
            speaker_id="sapi_huihui", session_id="local_tts_20261026",
            domain=fixture["domain"], utterance_kind="initial", source="synthetic",
            split="calibration", group_id=group, source_group_id=group, task_id=fixture["id"],
            reference_text=fixture["reference_text"], target=None, reference_slots=None,
            annotation_status="verified", annotator_id="synthetic_script_reference",
        )
    report = lint_corpus(corpus)
    report["context"] = context
    _write_json(paths["lint"], report)
    parser = argparse.ArgumentParser()
    register_commands(parser.add_subparsers(required=True), ROOT)
    command = ["transcribe-corpus", "--corpus-dir", str(corpus), "--output", str(paths["transcripts"]),
               "--backend", "vosk", "--split", "calibration"]
    if args.model_dir:
        command.extend(["--model-dir", str(args.model_dir)])
    if args.asr_python:
        command.extend(["--asr-python", str(args.asr_python)])
    batch_args = parser.parse_args(command)
    capture = io.StringIO()
    started = time.perf_counter()
    with redirect_stdout(capture):
        batch_status = batch_args.func(batch_args)
    batch_seconds = time.perf_counter() - started
    batch_summary = json.loads(capture.getvalue())
    attach_transcripts(corpus, paths["transcripts"], paths["attached"])
    evaluation = evaluate_transcripts(corpus, paths["attached"])
    evaluation["context"] = context
    evaluation["batch_execution"] = {**batch_summary, "return_code": batch_status,
                                     "wall_seconds": batch_seconds,
                                     "timing_scope": "sequential decoding with one model-loading subprocess per recording; not streaming latency"}
    _write_json(paths["evaluation"], evaluation)
    grounding = _grounding_smoke(corpus, paths["transcripts"], context)
    _write_json(paths["grounding"], grounding)
    return {"source": "synthetic", "human_recordings": 0, "fixture_count": len(fixtures),
            "corpus": str(corpus), "outputs": {key: str(value) for key, value in paths.items()},
            "lint_ok": report["ok"], "asr_errors": batch_summary["errors"],
            "cer": evaluation["overall"]["cer"], "character_edits": evaluation["overall"]["edits"],
            "reference_characters": evaluation["overall"]["reference_characters"],
            "position": evaluation["overall"]["position"], "negation": evaluation["overall"]["negation"],
            "grammar_counts": grounding["grammar_counts"], "decision_counts": grounding["decision_counts"],
            "semantic_accuracy": None, "robot_success_rate": None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", default=str(ROOT / "corpora" / "tts_smoke_20261026"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--manifest", default=str(ROOT / "data" / "speech_fixtures.synthetic" / "manifest.json"))
    parser.add_argument("--model-dir", help="Existing local Vosk model; default installed project model")
    parser.add_argument("--asr-python", help="Existing Vosk environment; default project .venv-asr")
    try:
        summary = run(parser.parse_args(argv))
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Smoke run failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if summary["lint_ok"] and not summary["asr_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
