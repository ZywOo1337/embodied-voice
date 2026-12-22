"""Run the current suite and save versioned, scoped verification evidence."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "test_results.v2.txt").write_text(stream.getvalue(), encoding="utf-8")
    record = {"version": "0.2.0", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "successful": result.wasSuccessful(), "tests_run": result.testsRun,
              "tests_passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
              "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
              "python": sys.version, "scope": "unit, regression, symbolic policy, data-isolation and loopback HTTP checks",
              "separate_evidence": {"browser": "demo_ui.verification.json", "actual_asr_synthetic": "asr_evaluation.synthetic.json"},
              "human_speech_validation": False, "physical_robot_connected": False,
              "paper_superiority_demonstrated": False}
    record["physical_robot_connected_scope"] = "This local test suite does not bind a robot transport; robot SSH and standing evidence are recorded separately."
    public_report = out / "public_aishell_hotwords235_20261027/evaluation.json"
    record["own_human_recording_validation"] = False
    compatibility = out / "robot_protocol_compatibility.20261027.json"
    if compatibility.exists():
        record["separate_evidence"]["remote_stdlib_codec_only"] = compatibility.name
        record["robot_ssh_access_evidence_available"] = True
        record["robot_action_transport_bound"] = False
    record["public_human_corpus_validation"] = public_report.exists()
    if public_report.exists():
        public = json.loads(public_report.read_text(encoding="utf-8"))
        record["human_speech_validation"] = public["worker_return_code"] == 0 and public["scores"]["decode_errors"] == 0
        record["separate_evidence"]["public_human_asr"] = str(public_report.relative_to(out)).replace("\\", "/")
    (out / "verification.v2.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    files = [path for directory in ("src", "tests", "tools", "web", "docs")
             for path in (ROOT / directory).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"]
    files.extend(ROOT / name for name in ("run.py", "run.ps1", "pyproject.toml", "README.md", "实施状态.md"))
    manifest = {"version": "0.2.0", "verified_at_utc": record["verified_at_utc"],
                "sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted(files)}}
    (ROOT / "artifacts/source_manifest.v2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
