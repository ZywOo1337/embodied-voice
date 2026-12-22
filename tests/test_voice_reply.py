import base64
import copy
import json
import re
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from embodied_voice.reply import parse_registered_answer
from embodied_voice.speech import AudioMetadata, Transcript
from embodied_voice.webapp import DemoSession, make_server


def transcript(text):
    # A declared test double, not real ASR evidence or an existing recording.
    return Transcript(text, "test_double", "not_real_weights", "unit_test_only",
                      AudioMetadata("private-test-path.wav", 16000, 1, 2, 1600, 0.1, "test-hash"))


class ReplyParsingTests(unittest.TestCase):
    def test_complete_number_aliases_propose_only_registered_labels(self):
        for text in ("选项 一", "第 一个", "1", "第一项。", "我选择选项一"):
            with self.subTest(text=text):
                self.assertEqual(parse_registered_answer(text, ("选项1", "选项2")), "选项1")
        self.assertIsNone(parse_registered_answer("选项三", ("选项1", "选项2")))

    def test_negation_revision_multiple_choices_and_uncertainty_are_not_guessed(self):
        for text in ("不是一是二", "选项一改成二", "一或者二", "选项1、选项2", "不确定一", "应该是二", "可能选项二", "左上角", "1.0", "", "一二"):
            with self.subTest(text=text):
                self.assertIsNone(parse_registered_answer(text, ("选项1", "选项2")))

    def test_exact_non_number_labels_do_not_use_similarity(self):
        self.assertEqual(parse_registered_answer("原 位", ("原位", "右区")), "原位")
        self.assertIsNone(parse_registered_answer("原味", ("原位", "右区")))
        self.assertIsNone(parse_registered_answer("1", ("选项1", "1")))


class SpeechPreviewTests(unittest.TestCase):
    def decode(self, session, text, purpose="command", source="synthetic"):
        ticket = session.begin_decode(purpose, source)
        return session.finish_decode(ticket, transcript(text))

    def test_command_preview_has_no_effect_until_single_use_confirmation(self):
        session = DemoSession()
        state = self.decode(session, "按机器人视角把蓝色棋子放到右上角")
        preview = state["speech_preview"]
        self.assertEqual(state["events"], [])
        self.assertEqual(state["scene"]["locations"]["blue_1"], "supply")
        self.assertTrue(preview["confirmation_required"])
        self.assertFalse(preview["acoustic_channel_calibrated"])
        self.assertNotIn("private-test-path", json.dumps(state))
        self.assertEqual(preview["speech"]["audio"]["sha256"], "test-hash")
        state = session.confirm_speech(preview["id"])
        self.assertEqual(state["scene"]["locations"]["blue_1"], "r1c3")
        self.assertIsNone(state["speech_preview"])
        self.assertEqual(state["events"][0]["input_confirmation"]["kind"], "human_confirmed_asr_text")
        with self.assertRaises(ValueError):
            session.confirm_speech(preview["id"])
        self.assertEqual(session.executor.applied_count, 1)

    def test_reply_preview_requires_human_confirmation_and_logs_actual_source(self):
        session = DemoSession()
        session.command("把蓝色棋子放到右上角")
        weights = copy.deepcopy(session.snapshot()["events"][0]["steps"][0]["candidate_weights"])
        state = self.decode(session, "选项二", "answer")
        preview = state["speech_preview"]
        self.assertEqual(preview["proposed_label"], "选项2")
        self.assertEqual(session.snapshot()["events"][0]["steps"][0]["candidate_weights"], weights)
        self.assertEqual(state["scene"]["locations"]["blue_1"], "supply")
        state = session.confirm_speech(preview["id"])
        self.assertEqual(state["scene"]["locations"]["blue_1"], "r3c1")
        reply = state["events"][0]["steps"][0]["speech_reply"]
        self.assertEqual(reply["confirmation"]["kind"], "human_confirmed_asr_label")
        self.assertFalse(reply["acoustic_channel_calibrated"])
        self.assertEqual(reply["source"], "synthetic")
        self.assertNotIn("typed_reply", state["events"][0]["steps"][0])

    def test_unmatched_reply_never_updates_belief_and_manual_choice_invalidates_preview(self):
        session = DemoSession()
        session.command("把蓝色棋子放到右上角")
        before = list(session.candidates)
        state = self.decode(session, "不是选项一，是选项二", "answer")
        preview = state["speech_preview"]
        self.assertIsNone(preview["proposed_label"])
        with self.assertRaises(ValueError):
            session.confirm_speech(preview["id"])
        self.assertEqual(session.candidates, before)
        self.assertEqual(session.executor.applied_count, 0)
        session.answer("选项1")
        with self.assertRaises(ValueError):
            session.confirm_speech(preview["id"])

    def test_new_command_discard_and_scene_changes_reject_old_previews(self):
        session = DemoSession()
        state = self.decode(session, "把蓝色棋子放到右上角")
        preview_id = state["speech_preview"]["id"]
        session.command("按机器人视角把蓝色棋子放到左下角")
        with self.assertRaises(ValueError):
            session.confirm_speech(preview_id)
        state = self.decode(session, "按机器人视角把蓝色棋子放到右上角")
        preview_id = state["speech_preview"]["id"]
        session.discard_speech(preview_id)
        with self.assertRaises(ValueError):
            session.confirm_speech(preview_id)
        state = self.decode(session, "按机器人视角把蓝色棋子放到右上角")
        session.executor.scene.version += 1
        with self.assertRaises(ValueError):
            session.confirm_speech(state["speech_preview"]["id"])

    def test_late_decode_cannot_replace_new_command_new_decode_or_reset(self):
        session = DemoSession()
        old = session.begin_decode("command", "unknown")
        session.command("按机器人视角把蓝色棋子放到左下角")
        with self.assertRaises(ValueError):
            session.finish_decode(old, transcript("按机器人视角把蓝色棋子放到右上角"))
        old = session.begin_decode()
        latest = session.begin_decode()
        with self.assertRaises(ValueError):
            session.finish_decode(old, transcript("按机器人视角把蓝色棋子放到右上角"))
        session.close()
        with self.assertRaises(ValueError):
            session.finish_decode(latest, transcript("按机器人视角把蓝色棋子放到右上角"))

    def test_pending_question_changes_reject_late_reply_and_failed_decode_is_not_replayed(self):
        session = DemoSession()
        with self.assertRaises(ValueError):
            session.begin_decode("answer")
        session.command("把蓝色棋子放到右上角")
        ticket = session.begin_decode("answer", "human")
        session.answer("选项1")
        with self.assertRaises(ValueError):
            session.finish_decode(ticket, transcript("选项二"))
        ticket = session.begin_decode()
        session.fail_decode(ticket)
        with self.assertRaises(ValueError):
            session.finish_decode(ticket, transcript("按机器人视角把蓝色棋子放到右上角"))


class SpeechHttpTests(unittest.TestCase):
    def setUp(self):
        self.server = make_server(0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/"
        self.open = build_opener(ProxyHandler({})).open
        with self.open(self.url) as response:
            page = response.read().decode("utf-8")
        self.token = re.search(r'<meta name="local-token" content="([^"]+)"', page).group(1)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def post(self, data):
        request = Request(self.url + "api", data=json.dumps(data).encode("utf-8"),
                          headers={"Content-Type": "application/json", "X-Local-Token": self.token})
        with self.open(request) as response:
            return json.load(response)

    def test_decode_then_confirm_and_reset_routes_use_revision_check(self):
        state = self.post({"action": "reset"})
        sid = state["session_id"]
        with patch("embodied_voice.vosk_speech.VoskLocalRecognizer") as recognizer:
            recognizer.return_value.transcribe.return_value = transcript("按机器人视角把蓝色棋子放到右上角")
            state = self.post({"action": "decode_wav", "session_id": sid,
                               "audio": base64.b64encode(b"unit-test-double").decode(), "source": "synthetic"})
        self.assertEqual(state["scene"]["locations"]["blue_1"], "supply")
        preview_id = state["speech_preview"]["id"]
        state = self.post({"action": "confirm_speech", "session_id": sid, "preview_id": preview_id})
        self.assertEqual(state["scene"]["locations"]["blue_1"], "r1c3")
        self.post({"action": "reset", "session_id": sid})
        with self.assertRaises(HTTPError) as context:
            self.post({"action": "confirm_speech", "session_id": sid, "preview_id": preview_id})
        self.assertEqual(context.exception.code, 400)
        context.exception.close()

    def test_reply_without_question_fails_before_any_recognizer_load(self):
        state = self.post({"action": "reset"})
        with patch("embodied_voice.vosk_speech.VoskLocalRecognizer") as recognizer:
            with self.assertRaises(HTTPError) as context:
                self.post({"action": "decode_wav", "session_id": state["session_id"], "purpose": "answer",
                           "audio": base64.b64encode(b"unit-test-double").decode()})
            self.assertEqual(context.exception.code, 400)
            context.exception.close()
            recognizer.assert_not_called()

    def test_decoder_race_with_new_command_rejects_late_result(self):
        state = self.post({"action": "reset"})
        sid = state["session_id"]
        entered, release = threading.Event(), threading.Event()
        errors = []
        def slow(_):
            entered.set()
            release.wait(timeout=4)
            return transcript("按机器人视角把蓝色棋子放到右上角")
        def decoding():
            try:
                self.post({"action": "decode_wav", "session_id": sid,
                           "audio": base64.b64encode(b"test-double").decode()})
            except HTTPError as error:
                errors.append(error.code)
                error.close()
        with patch("embodied_voice.vosk_speech.VoskLocalRecognizer") as recognizer:
            recognizer.return_value.transcribe.side_effect = slow
            thread = threading.Thread(target=decoding)
            thread.start()
            self.assertTrue(entered.wait(timeout=3))
            result = self.post({"action": "command", "session_id": sid,
                                "text": "按机器人视角把蓝色棋子放到左下角"})
            release.set()
            thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [400])
        self.assertEqual(result["scene"]["locations"]["blue_1"], "r3c1")

    def test_static_asset_whitelist_never_serves_project_or_private_files(self):
        for path in ("README.md", "../README.md", "%2e%2e/README.md", "outputs/local_status.html", "private/task.json"):
            with self.subTest(path=path), self.assertRaises(HTTPError) as context:
                self.open(self.url + path)
            self.assertEqual(context.exception.code, 404)
            context.exception.close()


if __name__ == "__main__":
    unittest.main()
