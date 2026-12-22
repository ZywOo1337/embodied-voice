"""Fetch the explicitly named ModelScope AISHELL-1 235-utterance subset.

No remote Python or dataset loading script is executed. Provider references
are isolated from public ASR jobs. A new destination is required on every run.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_voice.speech import validate_wav

DATASET = "speech_asr/speech_asr_aishell1_hotwords_testsets"
REVISION = "ef964ad921f1d1d7695e6f611034ab791aa072a5"
CSV_NAME = "speech_asr_aishell_hotwords_testsets.csv"
ZIP_NAME = "speech_asr_aishell_hotwords_testsets.zip"
API = f"https://www.modelscope.cn/api/v1/datasets/{DATASET}"
CARD_URL = f"https://www.modelscope.cn/datasets/{DATASET}"
EXPECTED_CSV_SHA256 = "9a2747768697037a66edac2e79859175de2bdabbb5d9fa46faf77f49e0b98125"
WAV_NAME = re.compile(r"^(BAC009(S\d{4})W\d{4})\.wav$")


def fetch(url: str, *, limit: int) -> bytes:
    request = Request(url, headers={"User-Agent": "embodied-voice-research-provenance/0.2"})
    with urlopen(request, timeout=90) as response:
        length = response.headers.get("Content-Length")
        if length and int(length) > limit:
            raise ValueError("Resource exceeds the declared bounded download size")
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Resource exceeded the bounded download size")
    return content


def parse_references(content: bytes) -> list[dict]:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if reader.fieldnames != ["Audio:FILE", "Text:LABEL"]:
        raise ValueError("Unexpected provider CSV columns")
    rows, seen = [], set()
    for row in reader:
        filename = PurePosixPath(row["Audio:FILE"]).name
        match = WAV_NAME.fullmatch(filename)
        if match is None or not isinstance(row["Text:LABEL"], str) or not row["Text:LABEL"].strip():
            raise ValueError("Provider row has invalid original ID or empty reference")
        recording_id, speaker_id = match.groups()
        if recording_id in seen:
            raise ValueError("Provider contains duplicate original recording IDs")
        seen.add(recording_id)
        rows.append({"recording_id": recording_id, "speaker_id": speaker_id,
                     "filename": filename, "reference_text": row["Text:LABEL"].strip()})
    if not rows:
        raise ValueError("Provider CSV is empty")
    return rows


def validated_wav_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    result = {}
    members = archive.infolist()
    if len(members) > 2000 or sum(item.file_size for item in members) > 128 * 1024 * 1024:
        raise ValueError("Archive expansion exceeds the expected subset size")
    for member in members:
        # ZipInfo can normalize Windows separators in ``filename``. Inspect
        # the raw stored name as well, before relying on any normalization.
        name = member.orig_filename
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
                or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError("Unsafe ZIP member path or symlink")
        if member.is_dir() or path.suffix.lower() != ".wav":
            continue
        match = WAV_NAME.fullmatch(path.name)
        if match is None or path.name in result:
            raise ValueError("Unknown or duplicate original waveform ID")
        result[path.name] = member
    return result


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def write_jsonl(path: Path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(destination: str | Path) -> dict:
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError("Destination already exists; use a new directory to preserve the snapshot")
    csv_url = API + "/repo?" + urlencode({"Revision": REVISION, "FilePath": CSV_NAME})
    csv_bytes = fetch(csv_url, limit=1024 * 1024)
    if hashlib.sha256(csv_bytes).hexdigest() != EXPECTED_CSV_SHA256:
        raise ValueError("Fixed provider CSV content differs from the reviewed revision")
    references = parse_references(csv_bytes)
    if len(references) != 235 or len({row["speaker_id"] for row in references}) != 20:
        raise ValueError("Reviewed subset must contain exactly 235 records and 20 speakers")
    metadata_url = API + "/oss/tree?" + urlencode({"Revision": "master", "MaxLimit": 100})
    metadata = json.loads(fetch(metadata_url, limit=1024 * 1024))
    resources = [item for item in metadata["Data"] if item["Key"] == ZIP_NAME]
    if len(resources) != 1 or resources[0]["Size"] != 32627563:
        raise ValueError("Reviewed provider archive key/size changed")
    resource = resources[0]
    signed_url = resource["Url"]
    parsed = urlsplit(signed_url)
    if parsed.scheme != "https" or parsed.hostname != "dataset-hub.oss-cn-hangzhou.aliyuncs.com":
        raise ValueError("Unexpected dataset archive host")
    card_url = API + "/repo?" + urlencode({"Revision": REVISION, "FilePath": "README.md"})
    card = fetch(card_url, limit=1024 * 1024)
    archive_bytes = fetch(signed_url, limit=40 * 1024 * 1024)
    if len(archive_bytes) != resource["Size"]:
        raise ValueError("Archive byte count differs from provider metadata")
    # All bounded network resources are fetched before reserving a destination.
    destination.mkdir(parents=True, exist_ok=False)
    audio_dir = destination / "audio"
    audio_dir.mkdir()
    (destination / CSV_NAME).write_bytes(csv_bytes)
    (destination / ZIP_NAME).write_bytes(archive_bytes)
    (destination / "provider_card.md").write_bytes(card)
    public_jobs, private_references = [], []
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = validated_wav_members(archive)
        if set(members) != {row["filename"] for row in references}:
            raise ValueError("Archive WAV IDs do not exactly match the provider CSV")
        if archive.testzip() is not None:
            raise ValueError("Archive CRC validation failed")
        for row in references:
            output = audio_dir / row["filename"]
            with archive.open(members[row["filename"]]) as source, output.open("xb") as target:
                shutil.copyfileobj(source, target)
            audio = validate_wav(output, sample_rate=16000, channels=1, sample_width_bytes=2)
            public_jobs.append({"recording_id": row["recording_id"], "original_dataset": "AISHELL-1",
                "subset": "ModelScope_hotword_targeted_test_subset_235_not_random_or_full_test",
                "speaker_id": row["speaker_id"], "split": "test", "source": "human_corpus_declared",
                "audio_path": str(output), "sha256": audio.sha256, "sample_rate": audio.sample_rate,
                "channels": audio.channels, "sample_width_bytes": audio.sample_width_bytes,
                "duration_seconds": audio.duration_seconds})
            private_references.append({"recording_id": row["recording_id"], "reference_text": row["reference_text"],
                "annotation_source": "provider_corpus_reference_not_independently_reverified"})
    write_jsonl(destination / "public_jobs.jsonl", public_jobs)
    write_jsonl(destination / "references.private.jsonl", private_references)
    provenance = {
        "schema_version": 1, "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_dataset": "AISHELL-1", "original_publisher": "Beijing Shell Shell Technology Co., Ltd.",
        "original_publication": "https://www.openslr.org/33/",
        "original_paper": "https://arxiv.org/abs/1709.05522",
        "subset_publisher_and_hosting": "ModelScope speech_asr account; secondary subset, not the original full release",
        "subset_card": CARD_URL, "provider_repo_revision": REVISION, "provider_csv_url": csv_url,
        "provider_card_url": card_url, "archive_discovery_api": metadata_url, "archive_oss_key": ZIP_NAME,
        "archive_oss_revision": "master (mutable); actual downloaded bytes pinned below",
        "archive_last_modified_unix": resource.get("LastModified"),
        "resource_bytes": {ZIP_NAME: len(archive_bytes), CSV_NAME: len(csv_bytes), "provider_card.md": len(card)},
        "resource_sha256": {ZIP_NAME: hashlib.sha256(archive_bytes).hexdigest(),
                            CSV_NAME: hashlib.sha256(csv_bytes).hexdigest(),
                            "provider_card.md": hashlib.sha256(card).hexdigest()},
        "checksum_scope": "locally verified snapshot hashes and fixed CSV digest, not a publisher signature",
        "license_source_notes": {"OpenSLR": "Apache License v2.0 listed", "ModelScope": "card lists Apache License 2.0 and also academic-use/noncommercial permission wording; original card retained"},
        "selection": "entire pre-existing hotword-targeted provider subset; no sampling by ASR output",
        "recording_count": len(public_jobs), "speaker_count": 20,
        "speaker_counts": dict(sorted(Counter(row["speaker_id"] for row in references).items())),
        "duration_seconds": sum(row["duration_seconds"] for row in public_jobs),
        "audio_format_verified": "16000 Hz mono PCM16 for all 235 WAVs",
        "synthetic": False, "source_authenticity_independently_verified": False,
        "independent_reference_reverification": False, "pretrained_model_training_overlap": "unknown",
        "hotword_list_passed_to_asr": False, "private_targets_or_references_in_public_jobs": False,
        "scope": "general Mandarin ASR benchmark subset, not embodied-task or interaction-success data",
    }
    write_json(destination / "provenance.json", provenance)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "data/public_aishell_hotwords_235"))
    args = parser.parse_args()
    result = prepare(args.output_dir)
    print(json.dumps({key: result[key] for key in ("recording_count", "speaker_count", "speaker_counts", "duration_seconds", "resource_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
