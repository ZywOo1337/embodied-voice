from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embodied_voice.cli import main


class CommandTests(unittest.TestCase):
    def run_command(self, arguments):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(arguments)

    def test_chinese_command_reaches_board_symbolic_goal(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "interaction.json"
            status = self.run_command(["interact", "--text", "按机器人视角把蓝色棋子放到右上角", "--output", str(output)])
            self.assertEqual(status, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(report["robot_connected"])
            self.assertEqual(report["events"][0]["scene_after"]["locations"]["blue_1"], "r1c3")

    def test_clarification_choice_is_used_instead_of_private_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "interaction.json"
            status = self.run_command(["interact", "--text", "把蓝色棋子放到右上角", "--answer", "2", "--output", str(output)])
            self.assertEqual(status, 0)
            result = json.loads(output.read_text(encoding="utf-8"))["events"][0]
            self.assertEqual(result["scene_after"]["locations"]["blue_1"], "r3c1")
            self.assertEqual(result["steps"][0]["decision"]["kind"], "ask")

    def test_rule_sorting_preserves_other_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sort.json"
            self.assertEqual(self.run_command(["interact", "--scene", "sorting", "--text", "把蓝色物体都放左区，黄色保持原位", "--output", str(output)]), 0)
            state = json.loads(output.read_text(encoding="utf-8"))["events"][0]["scene_after"]["locations"]
            self.assertEqual(state, {"blue_1": "left_zone", "blue_2": "left_zone", "yellow_1": "source_3"})

    def test_test_labels_are_refused_for_channel_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "rows.jsonl", Path(directory) / "model.json"
            row = {"split": "test", "question_family": "position", "true_answer": "left", "observed_answer": "right", "metadata": {"synthetic": True, "source": "test_fixture"}}
            source.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(self.run_command(["fit-channel", "--input", str(source), "--output", str(output)]), 2)
            self.assertFalse(output.exists())

    def test_abstract_robot_export_is_explicitly_unbound(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "contract.json"
            self.assertEqual(self.run_command(["export-contract", "--text", "按机器人方向把蓝色棋子放到右上角", "--output", str(output)]), 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["transport_status"], "UNBOUND_NO_ROBOT_COMMAND_SENT")

    def test_actual_asr_token_spaces_reach_goal_without_semantic_repair(self):
        from embodied_voice.grounding import normalize_transcript
        self.assertEqual(normalize_transcript("blue_1 r1c3 按 机器人 视角"), "blue_1 r1c3 按机器人视角")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "speech_interaction.json"
            transcript = unittest.mock.Mock(text="按 机器人 视角 把 蓝色 棋子 放到 右上 角")
            transcript.to_dict.return_value = {"text": transcript.text, "acoustic_confidence": None}
            with patch("embodied_voice.cli._recognizer") as factory:
                factory.return_value.transcribe.return_value = transcript
                status = self.run_command(["interact", "--wav", "external.wav", "--output", str(output)])
            self.assertEqual(status, 0)
            event = json.loads(output.read_text(encoding="utf-8"))["events"][1]
            self.assertEqual(event["text"], transcript.text)
            self.assertEqual(event["normalized_text"], "按机器人视角把蓝色棋子放到右上角")
            self.assertEqual(event["scene_after"]["locations"]["blue_1"], "r1c3")


if __name__ == "__main__":
    unittest.main()
