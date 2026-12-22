"""Command adapters for explicit recording imports and separate ASR scoring.

Batch decoding receives only the whitelist exported by ``export_asr_jobs``.
Only the explicit lint/scoring commands inspect private annotation files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from .recordings import (
    ANNOTATION_STATUSES,
    DOMAINS,
    SOURCES,
    SPLITS,
    UTTERANCE_KINDS,
    CorpusError,
    attach_transcripts,
    evaluate_transcripts,
    export_asr_jobs,
    generate_collection_plan,
    import_recording,
    lint_corpus,
)
from .speech import SpeechRecognitionError, Transcript


_IMPORT_FIELDS = (
    "recording_id", "speaker_id", "session_id", "domain", "utterance_kind",
    "source", "split", "group_id", "source_group_id", "task_id",
    "reference_text", "target", "reference_slots", "annotation_status", "annotator_id",
)
_REQUIRED_IMPORT_FIELDS = (
    "recording_id", "speaker_id", "session_id", "domain", "utterance_kind",
    "source", "split", "group_id",
)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _new_output_path(value: str | Path) -> Path:
    # Check the supplied name before resolving: a dangling symlink is also an
    # existing user entry, even when its target does not yet exist.
    path = Path(value).expanduser().absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists; choose a new path: {path}")
    return path


def _write_json_exclusive(path: Path, payload: object) -> None:
    text = _json(payload) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def _object_argument(value: str) -> dict:
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError("Object arguments must be valid JSON objects") from exc
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("Object arguments must be JSON objects")
    return result


def _collection_plan(args) -> int:
    result = generate_collection_plan(
        args.output, speaker_id=args.speaker_id, session_id=args.session_id,
        split=args.split, domains=args.domains, source=args.source,
    )
    print(_json(result))
    return 0


def _import_recording(args) -> int:
    metadata = {}
    if args.metadata:
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8-sig"))
        if not isinstance(metadata, dict):
            raise CorpusError("--metadata must contain one JSON object")
        unexpected = set(metadata) - set(_IMPORT_FIELDS)
        if unexpected:
            raise CorpusError("Unsupported import metadata fields: " + ", ".join(sorted(unexpected)))
    for field in _IMPORT_FIELDS:
        value = getattr(args, field)
        if value is not None:
            metadata[field] = value
    metadata.setdefault("annotation_status", "unannotated")
    missing = [field for field in _REQUIRED_IMPORT_FIELDS if metadata.get(field) is None]
    if missing:
        raise CorpusError("Import metadata requires: " + ", ".join(missing))
    # A WAV's origin cannot be inferred by listening or from the file name.
    # The caller must explicitly supply source=human|synthetic.
    result = import_recording(args.wav, args.corpus_dir, **metadata)
    print(_json(result))
    return 0


def _lint_corpus(args) -> int:
    output = _new_output_path(args.output) if args.output else None
    report = lint_corpus(args.corpus_dir, isolate_speakers=args.isolate_speakers,
                         isolate_sessions=args.isolate_sessions)
    if output:
        _write_json_exclusive(output, report)
        print(_json({"ok": report["ok"], "report": str(output), "statistics": report["statistics"]}))
    else:
        print(_json(report))
    return 0 if report["ok"] else 1


def _asr_jobs(args) -> int:
    output = _new_output_path(args.output)
    jobs = export_asr_jobs(args.corpus_dir, output, split=args.split)
    print(_json({"job_count": len(jobs), "output": str(output), "private_annotations_exported": False}))
    return 0


def _make_recognizer(args):
    root = args.recording_project_root
    if args.backend == "vosk":
        from .vosk_speech import VoskLocalRecognizer
        model = args.model_dir or root / "models" / "vosk-model-small-cn-0.22"
        executable = args.asr_python or root / ".venv-asr" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        return VoskLocalRecognizer(model, python_executable=executable)
    if not args.model_dir:
        raise CorpusError("FunASR requires an existing local --model-dir; no model will be downloaded")
    if args.asr_python:
        raise CorpusError("--asr-python currently selects the Vosk environment only")
    from .speech import FunASRLocalRecognizer
    return FunASRLocalRecognizer(args.model_dir, device="cpu")


def _error_row(job: dict, error: Exception) -> dict:
    return {
        "recording_id": job["recording_id"], "sha256": job["sha256"],
        "source": job["source"], "source_is_declaration": True, "split": job["split"],
        "error": str(error)[:4000] or type(error).__name__, "error_type": type(error).__name__,
    }


def _transcribe_corpus(args) -> int:
    output = _new_output_path(args.output)
    # Exporting uses a strict public-field whitelist and verifies current WAV
    # hashes. No annotation directory or reference text reaches the recognizer.
    with tempfile.TemporaryDirectory(prefix="embodied-voice-asr-jobs-") as temporary:
        jobs = export_asr_jobs(args.corpus_dir, Path(temporary) / "jobs.jsonl", split=args.split)
    recognizer, startup_error = None, None
    if jobs:
        try:
            recognizer = _make_recognizer(args)
        except (ValueError, OSError, RuntimeError) as exc:
            startup_error = exc
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for job in jobs:
            try:
                if startup_error is not None:
                    raise startup_error
                transcript = recognizer.transcribe(job["audio_path"])
                if not isinstance(transcript, Transcript):
                    raise SpeechRecognitionError("Recognizer did not return a speech.Transcript")
                if transcript.audio.sha256 != job["sha256"]:
                    raise SpeechRecognitionError("ASR audio hash differs from the exported job")
                if not isinstance(transcript.text, str) or not transcript.text.strip():
                    raise SpeechRecognitionError("Recognizer returned an empty transcript")
                row = {"recording_id": job["recording_id"], "sha256": job["sha256"],
                       "source": job["source"], "source_is_declaration": True, "split": job["split"],
                       **transcript.to_dict()}
                line = _json(row)
            except (ValueError, OSError, RuntimeError, TypeError) as exc:
                row = _error_row(job, exc)
                line = _json(row)
                errors += 1
            stream.write(line + "\n")
            stream.flush()
    print(_json({"job_count": len(jobs), "transcribed": len(jobs) - errors, "errors": errors,
                 "backend": args.backend, "output": str(output), "private_annotations_used": False,
                 "source_authenticity_verified": False}))
    return 1 if errors else 0


def _score_corpus(args) -> int:
    output = _new_output_path(args.output)
    attached = Path(args.attached).expanduser().absolute()
    if output.resolve() == attached.resolve():
        raise CorpusError("--attached and --output must name different files")
    if args.transcripts:
        attached = _new_output_path(attached)
        attach_transcripts(args.corpus_dir, args.transcripts, attached)
    report = evaluate_transcripts(args.corpus_dir, attached)
    _write_json_exclusive(output, report)
    print(_json({"output": str(output), "attached": str(attached), "overall": report["overall"],
                 "by_source": report["by_source"], "excluded_counts": report["excluded_counts"],
                 "source_authenticity_verified": False, "semantic_slot_accuracy": None}))
    return 0


def register_commands(subparsers, ROOT: str | Path) -> None:
    """Add six commands compatible with ``args.func(args)`` in the main CLI.

    All file outputs are new files. ``import-recording`` only appends a new ID
    through the guarded corpus API; this module never updates existing labels.
    """
    root = Path(ROOT).expanduser().resolve()
    plan = subparsers.add_parser("collection-plan", help="生成公开采集编号和私人任务卡；不录音")
    plan.add_argument("--output", required=True, help="新的采集计划目录")
    plan.add_argument("--speaker-id", required=True)
    plan.add_argument("--session-id", required=True)
    plan.add_argument("--split", choices=SPLITS, default="unassigned")
    plan.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    plan.add_argument("--source", choices=SOURCES, default="human", help="计划采集的声明来源；尚未录制音频")
    plan.set_defaults(func=_collection_plan)

    importing = subparsers.add_parser("import-recording", help="导入显式指定的WAV；来源必须声明")
    importing.add_argument("--wav", required=True)
    importing.add_argument("--corpus-dir", required=True)
    importing.add_argument("--metadata", help="含导入属性的JSON对象；显式命令行属性优先")
    choices = {"domain": DOMAINS, "utterance_kind": UTTERANCE_KINDS, "source": SOURCES,
               "split": SPLITS, "annotation_status": ANNOTATION_STATUSES}
    for field in _IMPORT_FIELDS:
        options = {"choices": choices[field]} if field in choices else {}
        if field in ("target", "reference_slots"):
            options["type"] = _object_argument
        importing.add_argument("--" + field.replace("_", "-"), **options)
    importing.set_defaults(func=_import_recording)

    lint = subparsers.add_parser("lint-corpus", help="检查音频完整性、来源分组和划分泄漏")
    lint.add_argument("--corpus-dir", required=True)
    lint.add_argument("--output", help="可选的新JSON报告文件；省略时打印报告")
    lint.add_argument("--isolate-speakers", action="store_true")
    session_flags = lint.add_mutually_exclusive_group()
    session_flags.add_argument("--isolate-sessions", dest="isolate_sessions", action="store_true")
    session_flags.add_argument("--no-isolate-sessions", dest="isolate_sessions", action="store_false")
    lint.set_defaults(func=_lint_corpus, isolate_sessions=True)

    jobs = subparsers.add_parser("asr-jobs", help="导出只含公开白名单属性的ASR任务")
    jobs.add_argument("--corpus-dir", required=True)
    jobs.add_argument("--output", required=True)
    jobs.add_argument("--split", choices=SPLITS)
    jobs.set_defaults(func=_asr_jobs)

    decoding = subparsers.add_parser("transcribe-corpus", help="用本地ASR逐条识别公开WAV任务；错误写入JSONL")
    decoding.add_argument("--corpus-dir", required=True)
    decoding.add_argument("--output", required=True, help="新的JSONL，拒绝覆盖")
    decoding.add_argument("--backend", choices=("vosk", "funasr"), default="vosk")
    decoding.add_argument("--model-dir", help="本地模型目录；FunASR必须显式指定")
    decoding.add_argument("--asr-python", help="Vosk独立Python；默认项目.venv-asr")
    decoding.add_argument("--split", choices=SPLITS)
    decoding.set_defaults(func=_transcribe_corpus, recording_project_root=root)

    scoring = subparsers.add_parser("score-corpus", help="按编号连接ASR结果，仅用已复核逐字稿评分")
    scoring.add_argument("--corpus-dir", required=True)
    scoring.add_argument("--transcripts", help="ASR JSON/JSONL输入；提供时新建--attached文件")
    scoring.add_argument("--attached", required=True, help="新建附件输出；无--transcripts时读取已有附件")
    scoring.add_argument("--output", required=True, help="新的JSON评分报告")
    scoring.set_defaults(func=_score_corpus)
