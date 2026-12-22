import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


TOOL = Path(__file__).resolve().parents[1] / "tools/inspect_robot_project.py"
spec = importlib.util.spec_from_file_location("robot_inspection_tool", TOOL)
inspection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspection)


class RobotInspectionTests(unittest.TestCase):
    def test_reads_explicit_source_hints_without_executing_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "executed.txt"
            (root / "reason.py").write_text(
                "from pathlib import Path\nPath(%r).write_text('unsafe')\n"
                "ROBOT_IP='192.0.2.10'\nTCP_PORT=1234\n"
                "def send_command():\n    pass\ndef on_feedback():\n    pass\n" % str(sentinel), encoding="utf-8")
            (root / "package.xml").write_text("<package><name>test_fixture</name></package>", encoding="utf-8")
            with patch.object(inspection.shutil, "which", return_value=None):
                report = inspection.inspect_projects([root])
            self.assertFalse(sentinel.exists())
            self.assertFalse(report["project_code_imported_or_executed"])
            self.assertFalse(report["network_connections_made"])
            source = next(item for item in report["files"] if item["path"] == "reason.py")
            self.assertEqual(len(source["sanitized_sha256"]), 64)
            self.assertFalse(source["protocol_support_proven"])
            self.assertEqual({item["name"] for item in source["communication_or_feedback_method_names"]}, {"send_command", "on_feedback"})

    def test_credentials_are_omitted_or_redacted_before_context_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            secret = "fixture-password-never-output"
            (root / ".env").write_text("PASSWORD=" + secret, encoding="utf-8")
            (root / "private_key.py").write_text("TCP_PORT='" + secret + "'", encoding="utf-8")
            (root / "control.py").write_text("password = (\n  '" + secret + "'\n)\nTCP_PORT=1234\nTCP_ENDPOINT='tcp://operator:urluserinfo-fixture@host:1234'\n", encoding="utf-8")
            report = inspection.inspect_projects([root])
            serialized = json.dumps(report)
            self.assertNotIn(secret, serialized)
            self.assertNotIn("urluserinfo-fixture", serialized)
            self.assertNotIn("private_key.py", serialized)
            source = report["files"][0]
            self.assertGreater(source["credential_like_lines_redacted"], 0)
            self.assertIn("TCP_PORT=1234", serialized)

    def test_large_file_and_output_caps_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vision.py").write_text("x" * 100, encoding="utf-8")
            report = inspection.inspect_projects([root], max_file_bytes=20)
            self.assertEqual(report["projects"][0]["skipped_reason_counts"]["file_size_limit"], 1)
            self.assertFalse(report["files"])
            with self.assertRaisesRegex(ValueError, "output limit"):
                inspection.inspect_projects([root], max_output_bytes=20)
            for value in (0, -1, True):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    inspection.inspect_projects([root], contexts_per_file=value)

    def test_symlink_escape_is_never_read(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "project"
            root.mkdir()
            outside = base / "outside.py"
            outside.write_text("TCP_PORT='outside-fixture-content'", encoding="utf-8")
            try:
                (root / "control.py").symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Host does not allow creating a symlink")
            report = inspection.inspect_projects([root])
            self.assertFalse(report["files"])
            self.assertEqual(report["projects"][0]["skipped_reason_counts"]["symlink_skipped"], 1)

    def test_cli_new_output_only_and_missing_explicit_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            self.assertEqual(inspection.main(["--root", str(root), "--output", str(output)]), 0)
            before = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "already exists"):
                inspection.main(["--root", str(root), "--output", str(output)])
            self.assertEqual(before, output.read_bytes())
            with self.assertRaises(ValueError):
                inspection.inspect_projects([root / "missing"])

    def test_root_symlink_and_outside_guards_refuse_before_file_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "control.py").write_text("TCP_PORT=1234", encoding="utf-8")
            with patch.object(inspection._COLLECTOR, "_symlink_component", return_value=True):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    inspection.inspect_projects([root])
            with patch.object(inspection._COLLECTOR, "_inside", return_value=False), \
                    patch.object(inspection._COLLECTOR.os, "open") as source_open:
                report = inspection.inspect_projects([root])
                source_open.assert_not_called()
                self.assertEqual(report["projects"][0]["skipped_reason_counts"]["outside_project_root"], 1)


if __name__ == "__main__":
    unittest.main()
