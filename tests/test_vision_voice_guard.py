from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.demo_vision_voice_guard import build_demo, main
from embodied_voice.speech import AudioMetadata, AudioValidationError, SpeechRecognitionError, Transcript


def report():
    return {"schema": "exploratory_color_candidates_v1", "source_image_sha256": "known-source",
            "projection": {"schema": "board_detection_projection_v1", "detections": [
                {"id": "blue_component_2", "color": "blue", "cell": "r2c1",
                 "reasons": ["bbox_crosses_or_nears_cell_boundary"]},
                {"id": "yellow_component_10", "color": "yellow", "cell": "r2c2",
                 "reasons": ["bbox_crosses_or_nears_cell_boundary"]},
                {"id": "blue_component_1", "color": "blue", "cell": None,
                 "reasons": ["outside_board"]},
            ]}}


class VisionVoiceGuardTests(unittest.TestCase):
    def test_clear_text_produces_semantic_candidate_but_never_a_command(self):
        with patch("socket.socket", side_effect=AssertionError("network forbidden")):
            result = build_demo(report(), "按机器人视角把蓝色棋子放到右上角")
        self.assertEqual(result["semantic_candidates"][0]["intent"]["effects"][0]["subject"], "blue_component_2")
        self.assertEqual(result["semantic_candidates"][0]["intent"]["effects"][0]["value"], "r1c3")
        self.assertEqual(result["policy_decision"]["kind"], "reobserve")
        self.assertEqual(result["guard"]["decision"], "defer")
        self.assertFalse(result["scene_for_parser_only"]["reliable"])
        self.assertEqual(result["scene_for_parser_only"]["unseen_cells"], "unknown_not_empty")
        self.assertIsNone(result["scene_for_parser_only"]["scene_age_seconds"])
        self.assertFalse(result["guard"]["physical_execution_allowed"])
        self.assertFalse(result["guard"]["robot_command_sent"])
        self.assertIsNone(result["guard"]["robot_action_payload"])
        self.assertIn("vision_candidates_have_boundary_or_overlap_warnings", result["guard"]["blocking_conditions"])

    def test_claimed_verification_in_input_cannot_enable_execution(self):
        source = report()
        source.update(visual_calibration_verified=True, physical_calibration_verified=True,
                      physical_object_binding_verified=True, physical_execution_ready=True)
        for item in source["projection"]["detections"]:
            item["reasons"] = []
        result = build_demo(source, "按机器人视角把蓝色棋子放到右上角")
        self.assertFalse(result["guard"]["physical_execution_allowed"])
        self.assertEqual(result["policy_decision"]["kind"], "reobserve")
        self.assertIn("unseen_cells_remain_unknown", result["guard"]["blocking_conditions"])

    def test_no_detections_do_not_prove_empty_cells(self):
        source = report()
        source["projection"]["detections"] = []
        result = build_demo(source, "按机器人视角把蓝色棋子放到右上角")
        self.assertTrue(result["semantic_candidates"][0]["intent"]["unknown"])
        self.assertEqual(result["scene_for_parser_only"]["unseen_cells"], "unknown_not_empty")
        self.assertIsNone(result["guard"]["robot_action_payload"])

    def test_unstated_view_retains_ambiguity_and_question(self):
        result = build_demo(report(), "把蓝色棋子放到右上角")
        destinations = {candidate["intent"]["effects"][0]["value"]
                        for candidate in result["semantic_candidates"]}
        self.assertEqual(destinations, {"r1c3", "r3c1"})
        self.assertEqual(len(result["semantic_questions"]), 1)
        self.assertEqual(result["guard"]["decision"], "defer")

    def test_bad_report_and_duplicate_ids_fail_closed(self):
        for source in ({}, {"schema": "exploratory_color_candidates_v1", "projection": []}):
            with self.subTest(source=source), self.assertRaises(ValueError):
                build_demo(source, "按机器人视角把蓝色棋子放到右上角")
        source = report()
        duplicate = copy.deepcopy(source["projection"]["detections"][0])
        source["projection"]["detections"].append(duplicate)
        with self.assertRaises(ValueError):
            build_demo(source, "按机器人视角把蓝色棋子放到右上角")

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source, output = p / "vision.json", p / "output.json"
            source.write_text(json.dumps(report()), encoding="utf-8")
            output.write_text("previous-evidence", encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--vision-report", str(source), "--text", "蓝色放右上", "--output", str(output)])
            self.assertEqual(output.read_text(encoding="utf-8"), "previous-evidence")

    def test_mock_wav_success_records_raw_asr_metadata_and_keeps_guard(self):
        audio = AudioMetadata("fixture.wav", 16000, 1, 2, 16000, 1.0, "fixture-sha")
        transcript = Transcript("按机器人视角 把蓝色棋子 放到右上角", "vosk_local", "local-model",
                                "fixture_provenance", audio, acoustic_confidence=None, model_version="mock")
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source, output = p / "vision.json", p / "output.json"
            source.write_text(json.dumps(report()), encoding="utf-8")
            with patch("tools.demo_vision_voice_guard.VoskLocalRecognizer") as recognizer, redirect_stdout(io.StringIO()):
                recognizer.return_value.transcribe.return_value = transcript
                code = main(["--vision-report", str(source), "--wav", "fixture.wav", "--asr-python", "existing-python",
                             "--model-dir", "existing-model", "--output", str(output)])
            recognizer.assert_called_once_with("existing-model", python_executable="existing-python")
            recognizer.return_value.transcribe.assert_called_once_with("fixture.wav")
            self.assertEqual(code, 0)
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["speech"]["status"], "decoded")
        self.assertEqual(result["speech"]["raw_transcript"], transcript.text)
        self.assertEqual(result["speech"]["transcript"]["audio"]["sha256"], "fixture-sha")
        self.assertIsNone(result["speech"]["transcript"]["acoustic_confidence"])
        self.assertEqual(result["semantic_candidates"][0]["intent"]["effects"][0]["value"], "r1c3")
        self.assertEqual(result["policy_decision"]["kind"], "reobserve")
        self.assertFalse(result["guard"]["robot_command_sent"])
        self.assertIsNone(result["guard"]["robot_action_payload"])

    def test_mock_wav_failure_writes_deferred_report_and_never_substitutes_text(self):
        audio = AudioMetadata("fixture.wav", 16000, 1, 2, 16000, 1.0, "fixture-sha")
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source, output = p / "vision.json", p / "failure.json"
            source.write_text(json.dumps(report()), encoding="utf-8")
            with patch("tools.demo_vision_voice_guard.VoskLocalRecognizer") as recognizer, \
                    patch("tools.demo_vision_voice_guard.validate_wav", return_value=audio), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                recognizer.return_value.transcribe.side_effect = SpeechRecognitionError("decode failed")
                code = main(["--vision-report", str(source), "--wav", "fixture.wav", "--output", str(output)])
            self.assertEqual(code, 2)
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["speech"]["status"], "decode_failed")
        self.assertEqual(result["speech"]["audio"]["sha256"], "fixture-sha")
        self.assertIsNone(result["speech"]["raw_transcript"])
        self.assertEqual(result["semantic_candidates"], [])
        self.assertEqual(result["guard"]["decision"], "defer")
        self.assertFalse(result["guard"]["robot_command_sent"])
        self.assertIsNone(result["guard"]["robot_action_payload"])

    def test_mock_invalid_wav_failure_records_metadata_error(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source, output = p / "vision.json", p / "failure.json"
            source.write_text(json.dumps(report()), encoding="utf-8")
            with patch("tools.demo_vision_voice_guard.VoskLocalRecognizer") as recognizer, \
                    patch("tools.demo_vision_voice_guard.validate_wav", side_effect=AudioValidationError("bad audio")), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                recognizer.return_value.transcribe.side_effect = AudioValidationError("bad audio")
                code = main(["--vision-report", str(source), "--wav", "bad.wav", "--output", str(output)])
            self.assertEqual(code, 2)
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertIsNone(result["speech"]["audio"])
        self.assertEqual(result["speech"]["audio_validation_error"]["type"], "AudioValidationError")
        self.assertEqual(result["policy_decision"]["reason"], "asr_decode_failed")
        self.assertFalse(result["guard"]["physical_execution_allowed"])

    def test_wav_and_text_are_mutually_exclusive_and_one_is_required(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            output = str(Path(directory) / "never.json")
            for sources in ([], ["--wav", "x.wav", "--text", "blue"]):
                with self.subTest(sources=sources), self.assertRaises(SystemExit):
                    main([*sources, "--output", output])
            self.assertFalse(Path(output).exists())


if __name__ == "__main__":
    unittest.main()
