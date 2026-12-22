#!/usr/bin/env python3
"""Bounded read-only source inspection. Python 3.8+, no project execution.

Keep collect_robot_project.py beside this file when copying it to a robot.
Only user-supplied project directories are scanned. No network or ROS calls.
"""
import argparse
from collections import Counter
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys


_HELPER_PATH = Path(__file__).resolve().with_name("collect_robot_project.py")
_SPEC = importlib.util.spec_from_file_location("_trusted_robot_source_collector", str(_HELPER_PATH))
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Keep collect_robot_project.py beside inspect_robot_project.py")
_COLLECTOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_COLLECTOR)  # Trusted bundled helper, never project code.

HINT = re.compile(r"\b(?:connect|bind|listen|accept|send(?:all|to)?|recv(?:from)?|socket|tcp|ack|feedback|callback|cancel|abort|stop|done|finish|success|complete)[A-Za-z_0-9]*\b", re.I)
ENDPOINT = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*(?:host|port|address|endpoint|ip)[A-Za-z_0-9]*\s*=|\b(?:host|port|address|endpoint|ip)\s*=", re.I)
FUNCTION = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(")
URL_USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/\s\"']+@")
IMPORTANT_NAMES = {"reason.py", "vision.py", "control.py", "package.xml"}


def inspect_projects(roots, max_files=300, max_file_bytes=512 * 1024,
                     max_total_bytes=5 * 1024 * 1024, max_scan_entries=10000,
                     max_output_bytes=1024 * 1024, contexts_per_file=8):
    if not roots or len(roots) > 2:
        raise ValueError("Supply one or two explicit project roots")
    for value in (max_output_bytes, contexts_per_file):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("Inspection limits must be positive integers")
    projects, files = [], []
    for index, raw_root in enumerate(roots, 1):
        root = Path(raw_root).expanduser().absolute()
        if not root.is_dir():
            raise ValueError("Explicit project root is missing or not a directory")
        if _COLLECTOR._symlink_component(root):
            raise ValueError("Project root contains a symlink component; give its real project path")
        content, manifest = _COLLECTOR.collect_sources(
            [("upper", root)], max_files=max_files, max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes, max_scan_entries=max_scan_entries)
        included = {item["path"]: item for item in manifest["files"]
                    if item["status"] in ("included", "redacted")}
        project_id = "project_%d" % index
        counts = Counter(item.get("reason", item["status"]) for item in manifest["files"]
                         if item["status"].startswith("skipped"))
        projects.append({"id": project_id, "explicit_root": str(root.resolve()),
                         "eligible_files": len(content), "source_bytes": manifest["totals"]["source_bytes"],
                         "skipped_reason_counts": dict(counts)})
        for member, sanitized in content:
            relative = member.split("/", 1)[1]
            record = included[member]
            text = sanitized.decode("utf-8")
            lines, contexts, methods = text.splitlines(), [], []
            for line_number, line in enumerate(lines, 1):
                function = FUNCTION.match(line)
                if function and HINT.search(function.group(1).replace("_", " ")):
                    methods.append({"name": function.group(1), "line": line_number})
                if "REDACTED" in line or URL_USERINFO.search(line) or not (HINT.search(line) or ENDPOINT.search(line)):
                    continue
                if len(contexts) < contexts_per_file:
                    contexts.append({"line": line_number, "text": line[:500],
                                     "truncated": len(line) > 500})
            path = Path(relative)
            if not (path.name in IMPORTANT_NAMES or path.suffix.lower() in (".msg", ".srv") or contexts or methods):
                continue
            files.append({"project_id": project_id, "path": relative,
                          "source_bytes": record["source_bytes"],
                          "sanitized_sha256": hashlib.sha256(sanitized).hexdigest(),
                          "hash_scope": "redacted_review_text_not_raw_source",
                          "credential_like_lines_redacted": len(record.get("redacted_lines", [])),
                          "communication_or_feedback_method_names": methods[:32],
                          "literal_or_method_contexts": contexts,
                          "context_limit": contexts_per_file,
                          "protocol_support_proven": False})
    result = {"schema_version": 1, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "operation": "read_only_bounded_source_inspection", "projects": projects, "files": files,
              "inspection_runtime": {"python_version": sys.version.split()[0], "sys_platform": sys.platform, "os_name": os.name},
              "ros_executable_locations_only": {name: shutil.which(name) for name in ("roscore", "ros2", "rosnode", "rostopic")},
              "network_connections_made": False, "project_code_imported_or_executed": False,
              "robot_commands_sent": False, "credentials_read_intentionally": False,
              "scope": "Names and sanitized source hints do not prove wire format, ACK/completion/cancellation support or physical correctness.",
              "limits": {"max_files_per_root": max_files, "max_file_bytes": max_file_bytes,
                         "max_total_bytes_per_root": max_total_bytes, "max_scan_entries_per_root": max_scan_entries,
                         "max_output_bytes": max_output_bytes, "contexts_per_file": contexts_per_file}}
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if len(encoded) > max_output_bytes:
        raise ValueError("Inspection output limit exceeded; narrow the roots or limits")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only robot project source inspection; never runs ROS or robot actions")
    parser.add_argument("--root", action="append", required=True, help="Explicit real project directory; repeat at most twice")
    parser.add_argument("--output", required=True, help="New JSON file, never overwritten")
    parser.add_argument("--max-files", type=int, default=300)
    parser.add_argument("--max-file-bytes", type=int, default=512 * 1024)
    parser.add_argument("--max-total-bytes", type=int, default=5 * 1024 * 1024)
    args = parser.parse_args(argv)
    output = Path(args.output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists; choose a new JSON path")
    if not output.parent.is_dir():
        raise ValueError("Output parent must already exist")
    result = inspect_projects(args.root, max_files=args.max_files,
                              max_file_bytes=args.max_file_bytes, max_total_bytes=args.max_total_bytes)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("Read-only inspection saved: %s" % output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print("Inspection failed: %s" % error, file=sys.stderr)
        raise SystemExit(2)
