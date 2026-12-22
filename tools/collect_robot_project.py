#!/usr/bin/env python3
"""Read-only, Python 3.8+ source export for the documented KUAVO projects.

No ROS import, robot command, subprocess, network request or environment dump.
Exported text is conservatively redacted and intended for source review only.
"""

import argparse
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import zipfile


DEFAULT_UPPER = "/home/leju_kuavo/kuavo_ros_application/src/kuavo_large_model/chess_upper"
DEFAULT_LOWER = "/home/lab/kuavo-ros-opensource/src/kuavo_humanoid_sdk/examples/chess_lower"
ALLOWED_SUFFIXES = {".py", ".launch", ".msg", ".srv"}
EXCLUDED_DIRECTORIES = {
    "__pycache__", "node_modules", "venv", "env", "models", "model", "weights",
    "recordings", "audio", "video", "videos", "logs", "build", "devel", "install",
}
SENSITIVE_NAME = re.compile(
    r"(?i)(?<![a-z0-9])(?:api[_-]?keys?|access[_-]?tokens?|refresh[_-]?tokens?|"
    r"auth[_-]?tokens?|passwords?|passwd|pwd|secrets?|client[_-]?secret|"
    r"private[_-]?key|authorization|tokens?)(?![a-z0-9])"
)
SENSITIVE_FILENAME = re.compile(
    r"(?i)(?<![a-z0-9])(?:credentials?|secrets?|passwords?|private[_-]?key|"
    r"id_rsa|id_ed25519|tokens?)(?![a-z0-9])"
)
LIKELY_LITERAL_SECRET = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|"
    r"(?i:Bearer)[ \t]+[A-Za-z0-9._~-]{16,})"
)


class ExportError(ValueError):
    pass


def _runtime_metadata():
    # Avoid platform.platform()/processor helpers, which may invoke uname(1).
    result = {"python": sys.version.split()[0], "sys_platform": sys.platform, "os_name": os.name}
    if hasattr(os, "uname"):
        info = os.uname()
        result.update({"system": info.sysname, "release": info.release, "machine": info.machine})
    elif hasattr(sys, "getwindowsversion"):
        info = sys.getwindowsversion()
        result.update({"system": "Windows", "release": "%s.%s" % (info.major, info.minor)})
    return result


def _source_allowed(name):
    path = Path(name)
    lower = name.lower()
    return (
        path.suffix.lower() in ALLOWED_SUFFIXES
        or name in {"CMakeLists.txt", "package.xml"}
        or (lower.startswith("readme") and path.suffix.lower() in {"", ".md", ".txt"})
    )


def _symlink_component(path):
    for part in (path,) + tuple(path.parents):
        if part.is_symlink():
            return True
    return False


def _inside(path, root):
    try:
        common = os.path.commonpath([str(path.resolve(strict=True)), str(root.resolve(strict=True))])
        return os.path.normcase(common) == os.path.normcase(str(root.resolve(strict=True)))
    except (OSError, ValueError, RuntimeError):
        return False


def _python_sensitive_lines(text):
    """Cover complete multiline assignment values when Python parses cleanly."""
    marked = set()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return marked, False

    def mark(node, start=None):
        first = start if start is not None else getattr(node, "lineno", 1)
        last = getattr(node, "end_lineno", None) or getattr(node, "lineno", first)
        marked.update(range(first, last + 1))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(SENSITIVE_NAME.search(ast.dump(target)) for target in targets):
                mark(node)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and SENSITIVE_NAME.search(key.value):
                    mark(value, getattr(key, "lineno", None))
        elif isinstance(node, ast.Call):
            if any(keyword.arg and SENSITIVE_NAME.search(keyword.arg) for keyword in node.keywords):
                mark(node)
    return marked, True


def redact_text(text, suffix):
    """Conservatively omit lines; exported source is not a deployment build."""
    lines = text.splitlines(keepends=True)
    marked, parsed = _python_sensitive_lines(text) if suffix == ".py" else (set(), None)
    continuation_depth = 0
    triple_quote = None
    private_block = False
    xml_fragment = False
    for number, line in enumerate(lines, 1):
        if "-----BEGIN " in line and "PRIVATE KEY-----" in line:
            private_block = True
        if private_block:
            marked.add(number)
            if "-----END " in line and "PRIVATE KEY-----" in line:
                private_block = False
            continue
        if triple_quote is not None:
            marked.add(number)
            if triple_quote in line:
                triple_quote = None
            continue
        if xml_fragment:
            marked.add(number)
            if ">" in line:
                xml_fragment = False
            continue
        if continuation_depth > 0:
            marked.add(number)
            continuation_depth += sum(line.count(x) for x in "([{") - sum(line.count(x) for x in ")]}")
            continue
        assignment_like = bool(re.search(r"[=:：]|\bset\s*\(", line, re.IGNORECASE))
        if (SENSITIVE_NAME.search(line) and assignment_like) or LIKELY_LITERAL_SECRET.search(line):
            marked.add(number)
        if number in marked:
            for quote in ('"""', "'''"):
                if line.count(quote) % 2:
                    triple_quote = quote
                    break
            continuation_depth = max(0, sum(line.count(x) for x in "([{") - sum(line.count(x) for x in ")]}"))
            if "<" in line and ">" not in line:
                xml_fragment = True
    output = []
    for number, line in enumerate(lines, 1):
        if number not in marked:
            output.append(line)
            continue
        indentation = line[:len(line) - len(line.lstrip())]
        ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
        marker = "<!-- REDACTED credential-like content -->" if suffix in {".xml", ".launch"} else "# REDACTED credential-like content"
        output.append(indentation + marker + ending)
    return "".join(output), sorted(marked), parsed


def collect_sources(roots, max_files=2000, max_file_bytes=1024 * 1024,
                    max_total_bytes=20 * 1024 * 1024, max_scan_entries=10000,
                    max_depth=16, max_path_chars=300):
    for value in (max_files, max_file_bytes, max_total_bytes, max_scan_entries, max_depth, max_path_chars):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ExportError("All export limits must be positive integers")
    manifest = {
        "format_version": 1,
        "purpose": "source_review_only_not_robot_deployment",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "runtime": _runtime_metadata(),
        "limits": {"max_files": max_files, "max_file_bytes": max_file_bytes, "max_total_bytes": max_total_bytes,
                   "max_scan_entries": max_scan_entries, "max_depth": max_depth, "max_path_chars": max_path_chars},
        "roots": [], "files": [],
        "redaction_notice": "Conservative automatic redaction is incomplete; inspect this archive before sharing. Redacted files may not run.",
    }
    content = []
    total_raw_bytes = 0
    scanned = 0
    seen_roots = set()

    def omit(member, reason, directory=False):
        manifest["files"].append({"path": member, "status": "skipped_directory" if directory else "skipped", "reason": reason})

    for label, raw_root in roots:
        if label not in {"upper", "lower"}:
            raise ExportError("Project labels must be upper or lower")
        root = Path(os.path.abspath(os.path.expanduser(str(raw_root))))
        record = {"label": label, "path": str(root), "exists": root.exists(), "status": "missing"}
        manifest["roots"].append(record)
        if _symlink_component(root):
            record["status"] = "symlink_component_skipped"
            continue
        if not root.is_dir():
            record["status"] = "missing_or_not_directory"
            continue
        canonical = os.path.normcase(str(root.resolve()))
        if canonical in seen_roots:
            record["status"] = "duplicate_root_skipped"
            continue
        seen_roots.add(canonical)
        record["status"] = "scanned"
        pending = [(root, 0)]
        while pending:
            directory, depth = pending.pop()
            try:
                with os.scandir(str(directory)) as entries:
                    children = []
                    for entry in entries:
                        scanned += 1
                        if scanned > max_scan_entries:
                            raise ExportError("Scan entry limit exceeded; narrow the project roots")
                        children.append(entry)
            except OSError:
                omit(label + "/" + directory.relative_to(root).as_posix(), "directory_unreadable", True)
                continue
            for entry in sorted(children, key=lambda item: item.name):
                path = Path(entry.path)
                relative = path.relative_to(root)
                member = label + "/" + relative.as_posix()
                if len(str(relative)) > max_path_chars:
                    omit(member, "path_length_limit", entry.is_dir(follow_symlinks=False))
                    continue
                if entry.is_symlink():
                    omit(member, "symlink_skipped")
                    continue
                if entry.name.startswith("."):
                    omit(member, "hidden_entry", entry.is_dir(follow_symlinks=False))
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.lower() in EXCLUDED_DIRECTORIES:
                        omit(member, "excluded_artifact_directory", True)
                    elif depth >= max_depth:
                        omit(member, "depth_limit", True)
                    else:
                        pending.append((path, depth + 1))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    omit(member, "not_regular_file")
                    continue
                if SENSITIVE_FILENAME.search(entry.name):
                    omit(member, "credential_like_filename")
                    continue
                if not _source_allowed(entry.name):
                    omit(member, "not_in_source_whitelist")
                    continue
                if not _inside(path, root):
                    omit(member, "outside_project_root")
                    continue
                try:
                    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                    descriptor = os.open(str(path), flags)
                    with os.fdopen(descriptor, "rb") as source:
                        file_stat = os.fstat(source.fileno())
                        if not stat.S_ISREG(file_stat.st_mode):
                            omit(member, "not_regular_file")
                            continue
                        if file_stat.st_size > max_file_bytes:
                            omit(member, "file_size_limit")
                            continue
                        raw = source.read(max_file_bytes + 1)
                except OSError:
                    omit(member, "file_unreadable_or_changed")
                    continue
                if len(raw) > max_file_bytes:
                    omit(member, "file_size_limit")
                    continue
                if b"\x00" in raw:
                    omit(member, "binary_content")
                    continue
                try:
                    text = raw.decode("utf-8-sig")
                except UnicodeDecodeError:
                    omit(member, "non_utf8_text")
                    continue
                if len(content) >= max_files:
                    raise ExportError("Source file count limit exceeded; narrow the roots or increase the limit explicitly")
                if total_raw_bytes + len(raw) > max_total_bytes:
                    raise ExportError("Total source size limit exceeded; narrow the roots or increase the limit explicitly")
                redacted, line_numbers, parsed = redact_text(text, path.suffix.lower())
                exported = redacted.encode("utf-8")
                total_raw_bytes += len(raw)
                content.append((member, exported))
                item = {"path": member, "status": "redacted" if line_numbers else "included", "source_bytes": len(raw),
                        "export_bytes": len(exported), "export_sha256": hashlib.sha256(exported).hexdigest()}
                if line_numbers:
                    item["redacted_lines"] = line_numbers
                if parsed is not None:
                    item["python_ast_parsed"] = parsed
                manifest["files"].append(item)
    manifest["totals"] = {
        "included_source_files": len(content), "source_bytes": total_raw_bytes,
        "export_bytes": sum(len(data) for _, data in content), "scanned_entries": scanned,
        "redacted_files": sum(item["status"] == "redacted" for item in manifest["files"]),
        "skipped_records": sum(item["status"].startswith("skipped") for item in manifest["files"]),
    }
    return content, manifest


def write_export(output, content, manifest):
    output = Path(output).expanduser().absolute()
    if output.suffix.lower() != ".zip":
        raise ExportError("Output must be a new .zip path")
    if not output.parent.is_dir():
        raise ExportError("Output parent directory must already exist")
    if output.exists() or output.is_symlink():
        raise ExportError("Output already exists; choose a new path")
    if not content:
        raise ExportError("No eligible source files found; no ZIP was written")
    created = False
    try:
        # x mode is exclusive even if a file appears after the existence check.
        with zipfile.ZipFile(str(output), "x", compression=zipfile.ZIP_DEFLATED) as archive:
            created = True
            for member, data in content:
                archive.writestr(member, data)
            archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    except Exception:
        if created and output.is_file() and not output.is_symlink():
            output.unlink()
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only KUAVO source export; never starts ROS or robot actions")
    parser.add_argument("--upper-root", default=DEFAULT_UPPER)
    parser.add_argument("--lower-root", default=DEFAULT_LOWER)
    parser.add_argument("--skip-upper", action="store_true")
    parser.add_argument("--skip-lower", action="store_true")
    parser.add_argument("--output", help="New ZIP path; never overwritten")
    parser.add_argument("--dry-run", action="store_true", help="Print a metadata/file-status manifest without writing ZIP")
    parser.add_argument("--max-files", type=int, default=2000)
    parser.add_argument("--max-file-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--max-total-bytes", type=int, default=20 * 1024 * 1024)
    parser.add_argument("--max-scan-entries", type=int, default=10000)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--max-path-chars", type=int, default=300)
    args = parser.parse_args(argv)
    if not args.dry_run and not args.output:
        parser.error("--output is required unless --dry-run is used")
    roots = []
    if not args.skip_upper:
        roots.append(("upper", args.upper_root))
    if not args.skip_lower:
        roots.append(("lower", args.lower_root))
    try:
        if not roots:
            raise ExportError("Select at least one project root")
        content, manifest = collect_sources(
            roots, max_files=args.max_files, max_file_bytes=args.max_file_bytes,
            max_total_bytes=args.max_total_bytes, max_scan_entries=args.max_scan_entries,
            max_depth=args.max_depth, max_path_chars=args.max_path_chars,
        )
        if args.dry_run:
            print(json.dumps({"dry_run": True, "manifest": manifest}, ensure_ascii=False, indent=2))
            return 0 if content else 2
        output = write_export(args.output, content, manifest)
        print(json.dumps({"ok": True, "output": str(output), "totals": manifest["totals"],
                          "review_required": True}, ensure_ascii=False, indent=2))
        return 0
    except (ExportError, OSError, zipfile.BadZipFile) as exc:
        message = str(exc) if isinstance(exc, ExportError) else "Filesystem/ZIP operation failed (%s)" % type(exc).__name__
        print(json.dumps({"ok": False, "error": message}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
