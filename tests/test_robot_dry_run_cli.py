from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embodied_voice.cli import main


class RobotDryRunCLITests(unittest.TestCase):
    def run_draft(self, text, scene="board"):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            with redirect_stdout(io.StringIO()), patch("socket.socket", side_effect=AssertionError("network forbidden")):
                code = main(["robot-dry-run", "--scene", scene, "--text", text, "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertFalse(report["robot_command_sent"])
        self.assertFalse(report["physical_verified"])
        self.assertFalse(report["ready_for_physical_execution"])
        return code, report

    def test_clear_instruction_has_only_unbound_protocol_draft(self):
        code, report = self.run_draft("按机器人视角把蓝色棋子放到右上角")
        self.assertEqual(code, 0)
        self.assertEqual(report["protocol_draft"]["wire_tuple"], ["move", 1, 1, 3])
        self.assertEqual(report["protocol_draft"]["source_identity"]["binding"], "unbound")
        self.assertEqual(report["scene_source"], "builtin_symbolic_fixture_not_camera")

    def test_ambiguous_instruction_records_block_without_wire_payload(self):
        code, report = self.run_draft("把蓝色棋子放到右上角")
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "blocked_by_semantic_decision")
        self.assertIsNone(report["protocol_draft"])

    def test_sorting_cannot_be_silently_encoded_as_board_motion(self):
        code, report = self.run_draft("把蓝色物体都放左区，黄色保持原位", "sorting")
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "blocked_by_legacy_capabilities")
        self.assertEqual(report["error"], "unsupported_scene_only_board")
        self.assertIsNone(report["protocol_draft"])
