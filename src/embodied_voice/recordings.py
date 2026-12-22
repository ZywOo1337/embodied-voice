"""Local, explicit WAV imports and label-separated corpus bookkeeping.

No function opens a microphone, generates speech, or invokes an ASR model.
``source`` is a user's declaration, never proof that a recording is human.
Private annotations are a workflow boundary, not encrypted storage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
from typing import Iterable
import unicodedata

from .speech import validate_wav


SOURCES = ("human", "synthetic")
SPLITS = ("train", "calibration", "validation", "test", "unassigned")
DOMAINS = ("board", "sorting")
UTTERANCE_KINDS = ("initial", "reply")
ANNOTATION_STATUSES = ("unannotated", "draft", "verified")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")


class CorpusError(ValueError):
    """A corpus record is invalid or cannot be joined unambiguously."""


def _identifier(value: str, field: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise CorpusError(f"{field} must be an anonymous ASCII identifier (letters/digits/_/-, 1-80 characters)")
    if value.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        raise CorpusError(f"{field} cannot be a reserved Windows device name")
    return value


def _choice(value: str, allowed: tuple[str, ...], field: str) -> str:
    if value not in allowed:
        raise CorpusError(f"{field} must be one of {', '.join(allowed)}")
    return value


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CorpusError(f"Invalid JSONL at {path.name}:{line_number}") from exc
        if not isinstance(row, dict):
            raise CorpusError(f"Expected a JSON object at {path.name}:{line_number}")
        rows.append(row)
    return rows


def _write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def _write_jsonl_exclusive(path: Path, rows: list[dict]) -> None:
    _write_exclusive(path, "".join(_json(row) + "\n" for row in rows))


def _within(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise CorpusError("Corpus paths must be non-empty relative paths")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise CorpusError("Corpus path escapes its root")
    return path


@contextmanager
def _corpus_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".recording_import.lock"
    try:
        handle = lock.open("x", encoding="ascii")
    except FileExistsError as exc:
        raise FileExistsError("Another import is in progress, or a previous import left .recording_import.lock; inspect before retrying") from exc
    try:
        with handle:
            handle.write("Local recording manifest import in progress\n")
            handle.flush()
            yield
    finally:
        lock.unlink(missing_ok=True)


_TASKS = {
    "board": (
        ("initial", "按机器人视角，把蓝色棋子放到右上角。", {"subject": "blue_1", "destination": "r1c3", "reference_frame": "robot"}, None),
        ("initial", "按我的视角，把蓝色棋子放到左上角。", {"subject": "blue_1", "destination_description": "用户视角左上角", "reference_frame": "user", "requires_viewpoint_calibration": True}, None),
        ("initial", "把蓝色棋子放到右上角，黄色棋子保持原位。", {"subject": "blue_1", "destination_description": "右上角", "preserve": ["yellow_1"], "reference_frame": "unspecified", "requires_clarification": True}, None),
        ("initial", "把蓝色棋子放到……上角。", {"requires_clarification": True, "unresolved": "destination"}, None),
        ("reply", "右上角。", {"answer_meaning": "right_upper"}, "请说明你指的是左上角还是右上角。"),
        ("reply", "三号。", {"answer_meaning": "region_3"}, "按机器人视角，左上是一号、右上是三号，请报告编号。"),
        ("reply", "不是，按我的视角。", {"answer_meaning": "user_frame_correction"}, "你指的是按机器人视角的位置吗？"),
        ("reply", "不是左上角，改成右上角。", {"answer_meaning": "destination_revision"}, "当前待确认的位置是左上角，你要确认还是修改？"),
    ),
    "sorting": (
        ("initial", "把蓝色物体都放到左区。", {"selection": "all_blue", "destination": "left_zone"}, None),
        ("initial", "把蓝色物体都放到右区，黄色保持原位。", {"selection": "all_blue", "destination": "right_zone", "preserve": ["yellow_1"]}, None),
        ("initial", "把那个放到左区。", {"destination": "left_zone", "unresolved": "subject", "requires_clarification": True}, None),
        ("initial", "别移动黄色物体。", {"preserve": ["yellow_1"], "requires_supported_intent_check": True}, None),
        ("reply", "蓝色的。", {"answer_meaning": "blue"}, "你指的是蓝色物体还是黄色物体？"),
        ("reply", "左区。", {"answer_meaning": "left_zone"}, "目标区域是左区还是右区？"),
        ("reply", "不是，黄色保持原位。", {"answer_meaning": "preserve_yellow"}, "你希望黄色物体也一起移动吗？"),
        ("reply", "不，改成右区。", {"answer_meaning": "right_zone_revision"}, "当前待确认的目标区域是左区，你要确认还是修改？"),
    ),
}


def generate_collection_plan(
    output_dir: str | Path,
    *,
    speaker_id: str,
    session_id: str,
    split: str = "unassigned",
    domains: Iterable[str] = DOMAINS,
    source: str = "human",
) -> dict:
    """Create public collection IDs and private Chinese task cards, without audio.

    Scripted references are ``task_card_only`` and are not verified transcripts.
    All generated files use exclusive creation; existing plans are never replaced.
    """
    _identifier(speaker_id, "speaker_id")
    _identifier(session_id, "session_id")
    _choice(split, SPLITS, "split")
    _choice(source, SOURCES, "source")
    selected = tuple(domains)
    if not selected or len(set(selected)) != len(selected):
        raise CorpusError("domains must contain distinct supported domains")
    for domain in selected:
        _choice(domain, DOMAINS, "domain")
    root = Path(output_dir).expanduser().resolve()
    public_path = root / "collection_manifest.jsonl"
    annotation_path = root / "private" / "task_annotations.jsonl"
    cards_path = root / "private" / "采集任务卡.md"
    for path in (public_path, annotation_path, cards_path):
        if path.exists():
            raise FileExistsError(f"Collection output already exists: {path}")
    public, annotations = [], []
    cards = ["# 中文指令与回答采集任务卡", "", "这是私人采集提示，不得交给ASR或策略模型。未录音、未复核前不构成实验真值。", "", "请使用匿名说话人与会话编号。重复、自由改述和真实改口要另行转写，不要直接复制任务卡作为逐字稿。", ""]
    for domain in selected:
        for index, (kind, text, target, question) in enumerate(_TASKS[domain], 1):
            task_id = f"{domain}_{index:02d}"
            recording_id = f"{speaker_id}_{session_id}_{task_id}"
            if len(recording_id) > 80:
                raise CorpusError("Combined speaker/session/task recording_id exceeds 80 characters")
            public.append({"schema_version": 1, "recording_id": recording_id, "task_id": task_id,
                           "speaker_id": speaker_id, "session_id": session_id, "domain": domain,
                           "utterance_kind": kind, "source": source, "source_is_declaration": True,
                           "split": split, "group_id": recording_id, "source_group_id": recording_id,
                           "status": "awaiting_user_recording"})
            annotations.append({"recording_id": recording_id, "task_id": task_id,
                                "reference_text": text, "target": target, "question_context": question,
                                "reference_slots": None, "annotation_status": "task_card_only",
                                "reference_is_verified_transcript": False})
            cards.extend([f"## {recording_id}", "", f"场景：{domain}；类型：{kind}；声明来源：{source}。", ""])
            if question:
                cards.extend([f"先播放或展示问题：{question}", ""])
            cards.extend([f"采集提示：{text}", "", "复核栏：实际逐字稿、目标、噪声条件、是否偏离提示、独立标注者。", ""])
    _write_jsonl_exclusive(public_path, public)
    _write_jsonl_exclusive(annotation_path, annotations)
    _write_exclusive(cards_path, "\n".join(cards) + "\n")
    return {"recording_count": len(public), "collection_manifest": str(public_path),
            "private_annotations": str(annotation_path), "private_task_cards": str(cards_path),
            "audio_recorded": False}


def import_recording(
    wav_path: str | Path,
    corpus_dir: str | Path,
    *,
    recording_id: str,
    speaker_id: str,
    session_id: str,
    domain: str,
    utterance_kind: str,
    source: str,
    split: str,
    group_id: str,
    source_group_id: str | None = None,
    task_id: str | None = None,
    reference_text: str | None = None,
    target: dict | None = None,
    reference_slots: dict | None = None,
    annotation_status: str = "unannotated",
    annotator_id: str | None = None,
) -> dict:
    """Validate and copy an explicitly supplied WAV; append public metadata.

    A source group must identify the original recording across noise variants.
    ``verified`` is an explicit annotation declaration, not a truth guarantee.
    """
    for field, value in (("recording_id", recording_id), ("speaker_id", speaker_id),
                         ("session_id", session_id), ("group_id", group_id)):
        _identifier(value, field)
    source_group_id = source_group_id or recording_id
    _identifier(source_group_id, "source_group_id")
    if task_id is not None:
        _identifier(task_id, "task_id")
    if annotator_id is not None:
        _identifier(annotator_id, "annotator_id")
    for value, allowed, label in ((domain, DOMAINS, "domain"), (utterance_kind, UTTERANCE_KINDS, "utterance_kind"),
                                  (source, SOURCES, "source"), (split, SPLITS, "split"),
                                  (annotation_status, ANNOTATION_STATUSES, "annotation_status")):
        _choice(value, allowed, label)
    if reference_text is not None and (not isinstance(reference_text, str) or not reference_text.strip()):
        raise CorpusError("reference_text must be non-empty text or None")
    for label, value in (("target", target), ("reference_slots", reference_slots)):
        if value is not None and not isinstance(value, dict):
            raise CorpusError(f"{label} must be an object or None")
    if annotation_status == "verified" and (reference_text is None and target is None):
        raise CorpusError("Verified annotations require reference_text or a target")
    if annotation_status == "verified" and not annotator_id:
        raise CorpusError("Verified annotations require an anonymous annotator_id")
    annotation = {"recording_id": recording_id, "annotation_status": annotation_status,
                  "reference_text": reference_text, "target": target, "reference_slots": reference_slots,
                  "annotator_id": annotator_id, "verification_is_declaration": True}
    annotation_text = _json(annotation) + "\n"
    original = validate_wav(wav_path)
    root = Path(corpus_dir).expanduser().resolve()
    relative_audio = f"recordings/{session_id}/{speaker_id}/{recording_id}.wav"
    relative_annotation = f"private_annotations/{recording_id}.json"
    destination = _within(root, relative_audio)
    annotation_file = _within(root, relative_annotation)
    with _corpus_lock(root):
        manifest = root / "manifest.jsonl"
        rows = _read_jsonl(manifest)
        if any(row.get("recording_id") == recording_id for row in rows):
            raise FileExistsError(f"recording_id already imported: {recording_id}")
        if destination.exists() or annotation_file.exists():
            raise FileExistsError("Recording or private annotation path already exists; choose a new recording_id")
        destination.parent.mkdir(parents=True, exist_ok=True)
        created_audio = False
        created_annotation = False
        try:
            with Path(original.path).open("rb") as incoming, destination.open("xb") as outgoing:
                created_audio = True
                shutil.copyfileobj(incoming, outgoing)
            copied = validate_wav(destination)
            if copied.sha256 != original.sha256:
                raise CorpusError("Input WAV changed during import")
            _write_exclusive(annotation_file, annotation_text)
            created_annotation = True
            record = {"schema_version": 1, "recording_id": recording_id,
                      "speaker_id": speaker_id, "session_id": session_id, "task_id": task_id,
                      "domain": domain, "utterance_kind": utterance_kind, "source": source,
                      "source_is_declaration": True, "split": split, "group_id": group_id,
                      "source_group_id": source_group_id, "audio_path": relative_audio,
                      "annotation_file": relative_annotation, "annotation_status": annotation_status,
                      "sha256": copied.sha256, "sample_rate": copied.sample_rate, "channels": copied.channels,
                      "sample_width_bytes": copied.sample_width_bytes, "frames": copied.frames,
                      "duration_seconds": copied.duration_seconds,
                      "imported_at_utc": datetime.now(timezone.utc).isoformat()}
            needs_separator = False
            if manifest.exists() and manifest.stat().st_size:
                with manifest.open("rb") as existing:
                    existing.seek(-1, 2)
                    needs_separator = existing.read(1) not in (b"\n", b"\r")
            with manifest.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(("\n" if needs_separator else "") + _json(record) + "\n")
        except Exception:
            if created_annotation:
                annotation_file.unlink(missing_ok=True)
            if created_audio:
                destination.unlink(missing_ok=True)
            raise
    return record


def _annotation(root: Path, row: dict) -> dict:
    path = _within(root, row["annotation_file"])
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or value.get("recording_id") != row.get("recording_id"):
        raise CorpusError("Private annotation does not match the recording_id")
    return value


def _counts(rows: list[dict]) -> dict:
    return {"recording_count": len(rows), "source_counts": dict(Counter(row.get("source", "invalid") for row in rows)),
            "split_counts": dict(Counter(row.get("split", "invalid") for row in rows)),
            "source_split_counts": {source: dict(Counter(row.get("split", "invalid") for row in rows if row.get("source") == source)) for source in SOURCES},
            "source_labels_are_declarations_not_authenticity_proof": True}


def lint_corpus(corpus_dir: str | Path, *, isolate_speakers: bool = False, isolate_sessions: bool = True) -> dict:
    """Check integrity, duplicate audio, grouping leakage and annotation readiness."""
    root = Path(corpus_dir).expanduser().resolve()
    issues: list[dict] = []
    if not (root / "manifest.jsonl").is_file():
        return {"ok": False, "issues": [{"severity": "error", "code": "missing_manifest", "detail": "No recordings have been imported into this corpus"}], "statistics": _counts([])}
    try:
        rows = _read_jsonl(root / "manifest.jsonl")
    except (OSError, CorpusError) as exc:
        return {"ok": False, "issues": [{"severity": "error", "code": "invalid_manifest", "detail": str(exc)}], "statistics": _counts([])}
    def issue(severity: str, code: str, recording_id: object, detail: str):
        issues.append({"severity": severity, "code": code, "recording_id": recording_id, "detail": detail})
    grouped: dict[str, dict[str, list[dict]]] = {
        field: defaultdict(list) for field in ("recording_id", "sha256", "group_id", "source_group_id", "speaker_id", "session_id")
    }
    verified_text_count = 0
    if not rows:
        issue("warning", "empty_corpus", None, "Manifest has no recordings")
    for row in rows:
        rid = row.get("recording_id")
        try:
            for field in ("recording_id", "speaker_id", "session_id", "group_id", "source_group_id"):
                _identifier(row.get(field), field)
            for field, choices in (("source", SOURCES), ("split", SPLITS), ("domain", DOMAINS), ("utterance_kind", UTTERANCE_KINDS)):
                _choice(row.get(field), choices, field)
            if not isinstance(row.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
                raise CorpusError("Invalid SHA256")
            for field, groups in grouped.items():
                groups[str(row.get(field))].append(row)
            audio = validate_wav(_within(root, row["audio_path"]))
            if audio.sha256 != row["sha256"]:
                issue("error", "hash_mismatch", rid, "Imported audio content no longer matches manifest")
            for field in ("sample_rate", "channels", "sample_width_bytes", "frames"):
                if getattr(audio, field) != row.get(field):
                    issue("error", "audio_metadata_mismatch", rid, field)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            issue("error", "invalid_audio_or_metadata", rid, str(exc))
        try:
            annotation = _annotation(root, row)
            status = annotation.get("annotation_status")
            if status != row.get("annotation_status"):
                issue("error", "annotation_status_mismatch", rid, "Manifest and annotation disagree")
            if status not in ANNOTATION_STATUSES:
                issue("error", "invalid_annotation_status", rid, str(status))
            elif status != "verified":
                issue("warning", "unverified_annotation", rid, "Excluded from reference-based evaluation")
            elif not annotation.get("annotator_id"):
                issue("error", "missing_annotator", rid, "Verified annotation needs an anonymous annotator_id")
            elif isinstance(annotation.get("reference_text"), str) and annotation["reference_text"].strip():
                verified_text_count += 1
            else:
                issue("warning", "missing_reference_text", rid, "Cannot calculate CER without verified reference text")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issue("error", "missing_or_invalid_annotation", rid, str(exc))
        if row.get("split") == "unassigned":
            issue("warning", "unassigned_split", rid, "Assign a split before calibration or evaluation")
    for rid, members in grouped["recording_id"].items():
        if len(members) > 1:
            issue("error", "duplicate_recording_id", rid, "Repeated recording_id in manifest")
    for digest, members in grouped["sha256"].items():
        if len(members) > 1:
            issue("warning", "duplicate_audio", None, f"Identical audio SHA256 has {len(members)} records: {digest}")
        if len({row.get("source") for row in members}) > 1:
            issue("error", "conflicting_source_declarations", None, f"The same audio hash has different source declarations: {digest}")
    fields = ["sha256", "group_id", "source_group_id"]
    if isolate_speakers:
        fields.append("speaker_id")
    if isolate_sessions:
        fields.append("session_id")
    for field in fields:
        for value, members in grouped[field].items():
            assigned = {row.get("split") for row in members if row.get("split") not in (None, "unassigned")}
            if len(assigned) > 1:
                issue("error", f"{field}_split_leakage", None, f"{field}={value} occurs in splits {sorted(assigned)}")
    statistics = _counts(rows)
    statistics["verified_reference_text_count"] = verified_text_count
    statistics["unique_audio_hash_count"] = len(grouped["sha256"])
    return {"ok": not any(item["severity"] == "error" for item in issues), "issues": issues,
            "statistics": statistics, "isolation": {"speakers": isolate_speakers, "sessions": isolate_sessions}}


def export_asr_jobs(corpus_dir: str | Path, output_path: str | Path, *, split: str | None = None) -> list[dict]:
    """Export whitelisted audio jobs; never read or export private annotations."""
    if split is not None:
        _choice(split, SPLITS, "split")
    root = Path(corpus_dir).expanduser().resolve()
    if not (root / "manifest.jsonl").is_file():
        raise CorpusError("No manifest.jsonl found; import explicit recordings before exporting ASR jobs")
    rows = _read_jsonl(root / "manifest.jsonl")
    jobs, seen = [], set()
    for row in rows:
        if split is not None and row.get("split") != split:
            continue
        rid = _identifier(row.get("recording_id"), "recording_id")
        if rid in seen:
            raise CorpusError("Cannot export duplicate recording_id")
        seen.add(rid)
        audio = validate_wav(_within(root, row["audio_path"]))
        if audio.sha256 != row.get("sha256"):
            raise CorpusError(f"Audio hash mismatch for {rid}")
        jobs.append({"schema_version": 1, "recording_id": rid, "audio_path": audio.path,
                     "sha256": audio.sha256, "source": _choice(row.get("source"), SOURCES, "source"),
                     "source_is_declaration": True, "split": row["split"], "group_id": row["group_id"],
                     "source_group_id": row["source_group_id"]})
    _write_jsonl_exclusive(Path(output_path).expanduser().resolve(), jobs)
    return jobs


def _transcript_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return _read_jsonl(path)
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list) and all(isinstance(row, dict) for row in value):
        return value
    raise CorpusError("Transcripts must be JSON object/list or JSONL objects")


def attach_transcripts(corpus_dir: str | Path, transcripts_path: str | Path, output_path: str | Path) -> list[dict]:
    """Join external ASR output by recording_id or an unambiguous audio hash.

    Accepts the JSON produced by ``speech.Transcript.to_dict``. Unknown, duplicate
    or contradictory joins fail instead of attributing text to another recording.
    """
    root = Path(corpus_dir).expanduser().resolve()
    manifest = _read_jsonl(root / "manifest.jsonl")
    by_id, by_hash = {}, defaultdict(list)
    for record in manifest:
        rid = record["recording_id"]
        if rid in by_id:
            raise CorpusError("Duplicate recording_id in manifest")
        by_id[rid] = record
        by_hash[record["sha256"]].append(record)
    attached, seen = [], set()
    for result in _transcript_rows(Path(transcripts_path)):
        digest = result.get("sha256")
        audio_info = result.get("audio")
        if digest is None and isinstance(audio_info, dict):
            digest = audio_info.get("sha256")
        rid = result.get("recording_id")
        if rid is None:
            matches = by_hash.get(digest, [])
            if len(matches) != 1:
                raise CorpusError("ASR output needs a recording_id or unique matching audio SHA256")
            record = matches[0]
            rid = record["recording_id"]
        else:
            _identifier(rid, "recording_id")
            if rid not in by_id:
                raise CorpusError(f"Unknown ASR recording_id: {rid}")
            record = by_id[rid]
        if rid in seen:
            raise CorpusError(f"Duplicate transcript for {rid}")
        seen.add(rid)
        if digest is not None and digest != record["sha256"]:
            raise CorpusError(f"ASR audio hash does not match recording_id {rid}")
        text = result.get("text")
        if result.get("error") is not None:
            row = {"recording_id": rid, "sha256": record["sha256"], "status": "error", "error": str(result["error"])}
        else:
            if not isinstance(text, str):
                raise CorpusError("ASR output must declare text (possibly empty) or an error")
            row = {"recording_id": rid, "sha256": record["sha256"], "status": "ok", "text": text}
            for field in ("provider", "model", "model_version", "provenance"):
                if result.get(field) is not None:
                    if not isinstance(result[field], str):
                        raise CorpusError(f"ASR {field} must be text")
                    row[field] = result[field]
            confidence = result.get("acoustic_confidence")
            if confidence is not None and (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1):
                raise CorpusError("Provided acoustic_confidence must be None or a finite value in [0, 1]")
            row["acoustic_confidence"] = confidence
        attached.append(row)
    _write_jsonl_exclusive(Path(output_path).expanduser().resolve(), attached)
    return attached


def normalize_transcript(text: str) -> str:
    """Explicit CER normalization: NFKC, lowercase, drop whitespace/punctuation."""
    if not isinstance(text, str):
        raise CorpusError("Transcript must be text")
    return "".join(char for char in unicodedata.normalize("NFKC", text).lower()
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


def _edit_counts(reference: list[str] | str, hypothesis: list[str] | str) -> dict:
    # Entries contain (distance, substitutions, deletions, insertions).
    previous = [(index, 0, 0, index) for index in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            diagonal = previous[j - 1]
            substitution = (diagonal[0] + (ref != hyp), diagonal[1] + (ref != hyp), diagonal[2], diagonal[3])
            deletion = (previous[j][0] + 1, previous[j][1], previous[j][2] + 1, previous[j][3])
            insertion = (current[j - 1][0] + 1, current[j - 1][1], current[j - 1][2], current[j - 1][3] + 1)
            current.append(min((substitution, deletion, insertion), key=lambda item: item[0]))
        previous = current
    edits, substitutions, deletions, insertions = previous[-1]
    return {"edits": edits, "substitutions": substitutions, "deletions": deletions,
            "insertions": insertions, "reference_units": len(reference),
            "error_rate": edits / len(reference) if reference else None}


def character_error_rate(reference: str, hypothesis: str) -> dict:
    """Character edit counts; empty reference has undefined CER (None)."""
    return _edit_counts(normalize_transcript(reference), normalize_transcript(hypothesis))


_POSITION = re.compile(r"第[一二三四五六七八九十0-9]+[行列]|[一二三四五六七八九十0-9]+号|左上角?|右上角?|左下角?|右下角?|左区|右区|左边|右边|左侧|右侧|中间|中央|中心|前面|后面|里面|外面|左|右|上|下")
_NEGATION = re.compile(r"不要|不用|不是|不能|不许|没有|禁止|别|不|未|没")


def critical_word_errors(reference: str, hypothesis: str) -> dict:
    """Lexical position/negation checks, NOT intent or slot accuracy."""
    ref, hyp = normalize_transcript(reference), normalize_transcript(hypothesis)
    return {"position": _edit_counts(_POSITION.findall(ref), _POSITION.findall(hyp)),
            "negation": _edit_counts(_NEGATION.findall(ref), _NEGATION.findall(hyp)),
            "semantic_slot_accuracy": None, "scope": "registered lexical tokens, not semantic intent correctness"}


def _aggregate(items: list[dict]) -> dict:
    reference_characters = sum(item["characters"]["reference_units"] for item in items)
    result = {"evaluated_recordings": len(items), "reference_characters": reference_characters}
    for field in ("edits", "substitutions", "deletions", "insertions"):
        result[field] = sum(item["characters"][field] for item in items)
    result["cer"] = result["edits"] / reference_characters if reference_characters else None
    for category in ("position", "negation"):
        units = sum(item["critical"][category]["reference_units"] for item in items)
        edits = sum(item["critical"][category]["edits"] for item in items)
        result[category] = {"reference_tokens": units, "edits": edits, "error_rate": edits / units if units else None}
    result["semantic_slot_accuracy"] = None
    return result


def evaluate_transcripts(corpus_dir: str | Path, attached_path: str | Path) -> dict:
    """Score only explicitly verified reference text; group declared sources."""
    root = Path(corpus_dir).expanduser().resolve()
    rows = _read_jsonl(root / "manifest.jsonl")
    by_id = {row["recording_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise CorpusError("Duplicate recording_id in manifest")
    transcripts, seen = {}, set()
    for transcript in _read_jsonl(Path(attached_path)):
        rid = transcript.get("recording_id")
        if rid in seen or rid not in by_id:
            raise CorpusError("Attached transcripts have a duplicate or unknown recording_id")
        if transcript.get("sha256") != by_id[rid]["sha256"]:
            raise CorpusError("Attached transcript hash does not match manifest")
        seen.add(rid)
        transcripts[rid] = transcript
    details, excluded = [], []
    for row in rows:
        rid = row["recording_id"]
        # Scoring also checks current bytes: stale manifests cannot authorize scoring.
        audio = validate_wav(_within(root, row["audio_path"]))
        if audio.sha256 != row["sha256"]:
            raise CorpusError(f"Audio hash mismatch for {rid}")
        annotation = _annotation(root, row)
        if (annotation.get("annotation_status") != "verified" or row.get("annotation_status") != "verified"
                or not annotation.get("annotator_id")):
            excluded.append({"recording_id": rid, "reason": "unverified_annotation"})
            continue
        reference = annotation.get("reference_text")
        if not isinstance(reference, str) or not reference.strip():
            excluded.append({"recording_id": rid, "reason": "missing_reference_text"})
            continue
        transcript = transcripts.get(rid)
        if transcript is None:
            excluded.append({"recording_id": rid, "reason": "missing_transcript"})
            continue
        if transcript.get("status") == "error":
            excluded.append({"recording_id": rid, "reason": "asr_error"})
            continue
        if transcript.get("status") != "ok" or not isinstance(transcript.get("text"), str):
            raise CorpusError("Malformed attached transcript")
        details.append({"recording_id": rid, "source": row["source"], "split": row["split"],
                        "characters": character_error_rate(reference, transcript["text"]),
                        "critical": critical_word_errors(reference, transcript["text"])})
    return {"schema_version": 1, "statistics": _counts(rows), "overall": _aggregate(details),
            "by_source": {source: _aggregate([item for item in details if item["source"] == source]) for source in SOURCES},
            "by_split": {split: _aggregate([item for item in details if item["split"] == split]) for split in SPLITS},
            "excluded_counts": dict(Counter(item["reason"] for item in excluded)), "excluded": excluded,
            "details": details, "normalization": "NFKC + lowercase + remove whitespace and Unicode punctuation",
            "source_authenticity_verified": False, "semantic_slot_accuracy": None,
            "scope": "ASR transcription and lexical critical-token evaluation; not robot or semantic-task success"}
