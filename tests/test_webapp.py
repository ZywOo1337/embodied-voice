import json
import re
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

urlopen = build_opener(ProxyHandler({})).open

from embodied_voice.webapp import DemoSession, make_server


class WebDemoTests(unittest.TestCase):
    def test_question_answer_changes_state_and_preserves_raw_input(self):
        session = DemoSession()
        state = session.command("把 蓝色 棋子 放到 右上 角")
        self.assertIsNotNone(state["question"])
        self.assertEqual(state["scene"]["locations"]["blue_1"], "supply")
        state = session.answer("选项2")
        self.assertEqual(state["scene"]["locations"]["blue_1"], "r3c1")
        self.assertTrue(state["events"][0]["steps"][-1]["execution"]["verified"])
        self.assertEqual(state["events"][0]["raw_text"], "把 蓝色 棋子 放到 右上 角")

    def test_new_instruction_supersedes_pending_question(self):
        session = DemoSession()
        session.command("把蓝色棋子放到右上角")
        state = session.command("按机器人视角把蓝色棋子放到左下角")
        self.assertEqual(state["command_version"], 2)
        self.assertEqual(state["scene"]["locations"]["blue_1"], "r3c1")
        with self.assertRaises(ValueError):
            session.answer("选项1")

    def test_occupied_goal_does_not_substitute_location(self):
        session = DemoSession()
        state = session.command("按机器人视角把蓝色棋子放到中间")
        self.assertEqual(state["events"][-1]["steps"][-1]["decision"]["kind"], "defer")
        self.assertEqual(state["scene"]["locations"]["blue_1"], "supply")

    def test_session_evidence_saved_with_no_robot_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            session = DemoSession("sorting", output_dir=directory)
            state = session.command("把蓝色物体都放左区，黄色保持原位")
            saved = json.loads((Path(directory) / f"{session.id}.json").read_text(encoding="utf-8"))
            self.assertFalse(saved["robot_connected"])
            self.assertEqual(state["scene"]["locations"]["yellow_1"], "source_3")

    def test_loopback_requests_require_token_and_matching_host(self):
        server = make_server(0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            with urlopen(url) as response:
                page = response.read().decode("utf-8")
            token = re.search(r'<meta name="local-token" content="([^"]+)"', page).group(1)
            bad = Request(url + "api", data=b'{"action":"reset"}', headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as context:
                urlopen(bad)
            self.assertEqual(context.exception.code, 403)
            context.exception.close()
            good = Request(url + "api", data=b'{"action":"reset"}', headers={"Content-Type": "application/json", "X-Local-Token": token})
            with urlopen(good) as response:
                self.assertFalse(json.load(response)["robot_connected"])
            invalid_host = Request(url, headers={"Host": "external.example"})
            with self.assertRaises(HTTPError) as context:
                urlopen(invalid_host)
            self.assertEqual(context.exception.code, 403)
            context.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
