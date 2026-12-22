"""Parse text or offline WAV against unverified visual candidates.

This development tool consumes an existing local color diagnostic JSON. It does
not open a camera, connect to a robot, or encode/send a robot command. WAV mode
uses the existing local Vosk adapter; no model is downloaded or installed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_voice.grounding import ground_text, normalize_transcript
from embodied_voice.models import Scene
from embodied_voice.policy import choose
from embodied_voice.speech import AudioValidationError, SpeechRecognitionError, validate_wav
from embodied_voice.vosk_speech import VoskLocalRecognizer


def build_demo(vision_report: dict, text: str) -> dict:
    """Create an always-blocked semantic demonstration from unverified boxes."""
    if not isinstance(vision_report, dict) or vision_report.get("schema") != "exploratory_color_candidates_v1":
        raise ValueError("unsupported_vision_report")
    projection = vision_report.get("projection")
    if not isinstance(projection, dict) or projection.get("schema") != "board_detection_projection_v1":
        raise ValueError("missing_or_invalid_projection")
    detections = projection.get("detections")
    if not isinstance(detections, list):
        raise ValueError("invalid_detections")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text_required")

    regions = tuple(f"r{row}c{col}" for row in range(1, 4) for col in range(1, 4))
    locations, attributes, candidates = {}, {}, []
    for item in detections:
        if not isinstance(item, dict):
            raise ValueError("invalid_detection")
        identity, color, cell = item.get("id"), item.get("color"), item.get("cell")
        reasons = item.get("reasons")
        if (not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,99}", identity)
                or color not in ("blue", "yellow") or not isinstance(reasons, list)
                or any(not isinstance(reason, str) for reason in reasons)):
            raise ValueError("invalid_detection_fields")
        if cell is None:
            continue  # Outside/ambiguous components are not assigned an object location.
        if cell not in regions or identity in locations:
            raise ValueError("invalid_or_duplicate_candidate")
        locations[identity] = cell
        attributes[identity] = {"color": color}
        candidates.append({"candidate_id": identity, "proposed_color": color,
                           "proposed_image_cell": cell, "source_reasons": list(reasons),
                           "color_verified": False, "location_verified": False,
                           "physical_identity_bound": False})

    # Version 1 and age 0 are parser placeholders, NOT evidence of a live or
    # fresh sensor state. Reliability is always false regardless of input.
    scene = Scene("board", 1, locations, regions, attributes=attributes,
                  reliable=False, age_seconds=0.0)
    public = ground_text(text, scene)
    decision = choose(public.candidates, scene, public.questions, public.channels)
    if decision.kind != "reobserve" or decision.plan is not None:
        raise RuntimeError("unsafe_policy_result_for_unreliable_scene")
    blockers = [
        "candidate_colors_positions_unconfirmed",
        "visual_corners_and_pose_not_verified",
        "scene_age_and_command_revision_not_bound",
        "unseen_cells_remain_unknown",
        "image_grid_to_robot_grid_unverified",
        "physical_xyz_calibration_unverified",
        "physical_source_identity_and_inventory_unbound",
        "robot_action_transport_not_bound",
    ]
    if any(candidate["source_reasons"] for candidate in candidates):
        blockers.insert(1, "vision_candidates_have_boundary_or_overlap_warnings")
    return {
        "schema": "vision_voice_guard_demo_v1",
        "mode": "offline_text_against_unverified_vision_candidates",
        "text": text,
        "normalized_text": normalize_transcript(text),
        "text_source": "typed_text_no_microphone_or_asr",
        "vision_source_image_sha256": vision_report.get("source_image_sha256"),
        "visual_candidates": candidates,
        "scene_for_parser_only": {
            "id": scene.id, "locations": dict(scene.locations),
            "attributes": dict(scene.attributes), "regions": list(scene.regions),
            "reliable": False, "scene_version": None, "scene_age_seconds": None,
            "parser_version_placeholder": 1,
            "parser_age_placeholder_seconds": 0.0,
            "placeholder_age_is_not_freshness_evidence": True,
            "unseen_cells": "unknown_not_empty",
        },
        "semantic_candidate_source": public.evidence_source,
        "semantic_candidates": [asdict(candidate) for candidate in public.candidates],
        "semantic_questions": [asdict(question) for question in public.questions],
        "policy_decision": asdict(decision),
        "guard": {"decision": "defer", "blocking_conditions": blockers,
                  "physical_execution_allowed": False, "robot_command_sent": False,
                  "robot_action_payload": None},
        "physical_calibration_verified": False,
        "physical_identity_verified": False,
        "physical_completion_verified": False,
        "paper_superiority_demonstrated": False,
    }


def _decode_failure(wav_path, error, vision_report):
    """A decoding failure cannot turn into a semantic candidate or action."""
    audio, validation_error = None, None
    try:
        audio = validate_wav(wav_path, sample_rate=16000, channels=1, sample_width_bytes=2).to_dict()
    except (AudioValidationError, OSError, ValueError) as exc:
        validation_error = {"type": type(exc).__name__, "message": str(exc)[:500]}
    return {
        "schema": "vision_voice_guard_demo_v1",
        "mode": "offline_wav_decode_failed",
        "text": None, "normalized_text": None,
        "text_source": "local_vosk_decode_failed_no_transcript",
        "speech": {"status": "decode_failed", "provider": "vosk_local",
                   "requested_wav_path": str(Path(wav_path).expanduser().resolve()),
                   "audio": audio, "audio_validation_error": validation_error,
                   "error": {"type": type(error).__name__, "message": str(error)[:500]},
                   "raw_transcript": None,
                   "source_type": "not_inferred_from_filename_or_audio"},
        "vision_source_image_sha256": vision_report.get("source_image_sha256"),
        "semantic_candidates": [], "semantic_questions": [],
        "policy_decision": {"kind": "defer", "reason": "asr_decode_failed", "plan": None},
        "guard": {"decision": "defer", "blocking_conditions": ["asr_decode_failed"],
                  "physical_execution_allowed": False, "robot_command_sent": False,
                  "robot_action_payload": None},
        "physical_calibration_verified": False,
        "physical_identity_verified": False,
        "physical_completion_verified": False,
        "paper_superiority_demonstrated": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-report", default=str(ROOT / "outputs/board_color_smoke.20261027/report.json"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Typed Chinese instruction; not ASR output")
    source.add_argument("--wav", help="Local 16 kHz mono PCM16 WAV decoded using Vosk")
    parser.add_argument("--asr-python", help="Existing Vosk environment Python; defaults to .venv-asr")
    parser.add_argument("--model-dir", help="Existing Vosk model directory; defaults to models/vosk-model-small-cn-0.22")
    parser.add_argument("--output", required=True, help="New JSON path; existing files are never replaced")
    args = parser.parse_args(argv)
    path = Path(args.output)
    if path.exists() or path.is_symlink():
        parser.error("Refusing to overwrite an existing report")
    try:
        raw = Path(args.vision_report).read_bytes()
        vision = json.loads(raw)
        if not isinstance(vision, dict) or vision.get("schema") != "exploratory_color_candidates_v1":
            raise ValueError("unsupported_vision_report")
        if args.wav:
            try:
                recognizer = VoskLocalRecognizer(args.model_dir, python_executable=args.asr_python)
                transcript = recognizer.transcribe(args.wav)
                if not isinstance(transcript.text, str) or not transcript.text.strip():
                    raise SpeechRecognitionError("Vosk未识别到有效文本")
            except (SpeechRecognitionError, AudioValidationError, OSError, ValueError) as error:
                result = _decode_failure(args.wav, error, vision)
            else:
                result = build_demo(vision, transcript.text)
                result["mode"] = "offline_vosk_wav_against_unverified_vision_candidates"
                result["text_source"] = "actual_local_vosk_wav_decode"
                result["speech"] = {"status": "decoded", "raw_transcript": transcript.text,
                                    "transcript": transcript.to_dict(),
                                    "source_type": "not_inferred_from_filename_or_audio"}
        else:
            result = build_demo(vision, args.text)
        result["vision_report_sha256"] = hashlib.sha256(raw).hexdigest()
        result["vision_report_path"] = str(Path(args.vision_report).resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        print(f"无法生成演示记录：{error}", file=sys.stderr)
        return 2
    if result.get("speech", {}).get("status") == "decode_failed":
        print("语音解码失败，未生成语义候选，暂缓物理执行。", file=sys.stderr)
        print(f"失败记录：{path.resolve()}")
        return 2
    print(f"语义候选：{len(result['semantic_candidates'])}；视觉场景未确认，暂缓物理执行。")
    print(f"记录：{path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
