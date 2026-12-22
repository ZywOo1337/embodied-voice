"""Check a downloaded public snapshot against its fixed provider references."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_public_aishell import CSV_NAME, EXPECTED_CSV_SHA256, parse_references


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/public_aishell_hotwords_235")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/public_aishell_hotwords235_20261027/reference_integrity.json")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/vosk-model-small-cn-0.22")
    args = parser.parse_args()
    source = args.prepared / CSV_NAME
    if digest(source) != EXPECTED_CSV_SHA256:
        raise ValueError("Fixed provider CSV checksum differs")
    expected = {row["recording_id"]: row["reference_text"] for row in parse_references(source.read_bytes())}
    references_path = args.prepared / "references.private.jsonl"
    rows = [json.loads(line) for line in references_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    actual = {row["recording_id"]: row["reference_text"] for row in rows}
    if len(actual) != len(rows) or actual != expected:
        raise ValueError("Private references differ from the fixed provider CSV")
    result = {"audited_at_utc": datetime.now(timezone.utc).isoformat(), "reference_count": len(rows),
              "all_references_match_fixed_provider": True, "provider_csv_sha256": digest(source),
              "reference_file_sha256": digest(references_path),
              "model_directory": str(args.model_dir.resolve()),
              "model_asset_sha256": {path.relative_to(args.model_dir).as_posix(): digest(path)
                                     for path in sorted(args.model_dir.rglob("*")) if path.is_file()},
              "audit_scope": "Independent snapshot integrity check during the initial decode; no references passed to the worker, no model tuning or redecode",
              "independent_human_retranscription": False}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"reference_count": len(rows), "matches_provider": True, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
