import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "probe_robot_runtime.py"
_SPEC = importlib.util.spec_from_file_location("_robot_runtime_probe_under_test", _TOOL_PATH)
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def _remote_snapshot(master_available=True):
    return {"operation": "read_only_robot_runtime_probe", "robot_command_sent": False,
            "created_utc": "2026-10-27T04:00:00+00:00",
            "ros_master": {"available": master_available}, "nodes": []}


class RobotRuntimeProbeTests(unittest.TestCase):
    def test_existing_output_is_preserved_without_invoking_ssh(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.json"
            output.write_text("keep", encoding="utf-8")
            with mock.patch.object(probe.subprocess, "run") as run:
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        probe.main(["--output", str(output)])
                self.assertEqual(raised.exception.code, 2)
                run.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_output_is_required_and_host_is_restricted(self):
        for arguments in ([], ["--host", "192.0.2.10", "--output", "unused.json"]):
            with self.subTest(arguments=arguments):
                with mock.patch.object(probe.subprocess, "run") as run:
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            probe.main(arguments)
                    run.assert_not_called()
        with self.assertRaises(ValueError):
            probe.probe_robot_runtime("unreviewed-host")

    def test_ssh_failure_never_marks_connected_even_if_stdout_looks_valid(self):
        completed = subprocess.CompletedProcess([], 255, json.dumps(_remote_snapshot()),
                                                "Permission denied")
        with mock.patch.object(probe.subprocess, "run", return_value=completed):
            report = probe.probe_robot_runtime()
        self.assertFalse(report["ssh_connected"])
        self.assertFalse(report["snapshot_received"])
        self.assertIsNone(report["remote"])
        self.assertFalse(report["robot_command_sent"])

    def test_timeout_and_missing_ssh_stay_unconnected(self):
        for error in (subprocess.TimeoutExpired("ssh", 32), FileNotFoundError("ssh")):
            with self.subTest(error=error):
                with mock.patch.object(probe.subprocess, "run", side_effect=error):
                    report = probe.probe_robot_runtime()
                self.assertFalse(report["ssh_connected"])
                self.assertFalse(report["snapshot_received"])

    def test_success_saves_new_json_and_uses_only_the_fixed_ssh_script(self):
        completed = subprocess.CompletedProcess([], 0, json.dumps(_remote_snapshot()), "")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new.json"
            with mock.patch.object(probe.subprocess, "run", return_value=completed) as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    status = probe.main(["--host", "kuavo-upper", "--output", str(output)])
            self.assertEqual(status, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(report["ssh_connected"])
            self.assertTrue(report["snapshot_received"])
            self.assertFalse(report["robot_command_sent"])
            arguments, options = run.call_args
            self.assertEqual(arguments[0], ["ssh", "-o", "BatchMode=yes", "-o",
                                           "ConnectTimeout=6", "kuavo-upper", "python3", "-"])
            self.assertEqual(options["input"], probe.REMOTE_PROBE_SCRIPT)
            self.assertFalse(options.get("shell", False))

    def test_master_unavailable_does_not_become_ready_from_ssh_success(self):
        completed = subprocess.CompletedProcess([], 0, json.dumps(_remote_snapshot(False)), "")
        with mock.patch.object(probe.subprocess, "run", return_value=completed):
            report = probe.probe_robot_runtime()
        self.assertTrue(report["ssh_connected"])
        self.assertFalse(report["remote"]["ros_master"]["available"])
        self.assertNotIn("robot_ready", report)

    def test_invalid_remote_json_is_not_a_received_snapshot(self):
        invalid = _remote_snapshot()
        invalid["robot_command_sent"] = True
        for stdout in ("banner\n{}", "[]", json.dumps(invalid)):
            with self.subTest(stdout=stdout):
                completed = subprocess.CompletedProcess([], 0, stdout, "")
                with mock.patch.object(probe.subprocess, "run", return_value=completed):
                    report = probe.probe_robot_runtime()
                self.assertFalse(report["snapshot_received"])
                self.assertIsNone(report["remote"])

    def test_source_is_ascii_read_only_and_master_method_whitelist_is_exact(self):
        source = probe.REMOTE_PROBE_SCRIPT
        source.encode("ascii")
        tree = ast.parse(source, feature_version=(3, 8))
        methods = set()
        forbidden = {"ServiceProxy", "Publisher", "Subscriber", "publish", "subscribe",
                     "init_node", "init_robot", "grip_all", "set_head_target",
                     "move_arm_to_position", "system", "Popen", "run", "connect"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                function = node.func
                if isinstance(function, ast.Attribute):
                    self.assertNotIn(function.attr, forbidden)
                    if isinstance(function.value, ast.Name) and function.value.id == "master":
                        methods.add(function.attr)
                elif isinstance(function, ast.Name):
                    self.assertNotIn(function.id, forbidden)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                           else [node.module])
                for name in modules:
                    self.assertIn(name, {"datetime", "json", "os", "socket", "xmlrpc.client"})
        self.assertEqual(methods, {"getSystemState", "getParam"})
        ast.parse(_TOOL_PATH.read_text(encoding="utf-8"), feature_version=(3, 8))

    def test_remote_script_filters_metadata_and_never_invokes_control_services(self):
        master = mock.Mock(spec=["getSystemState", "getParam"])
        master.getSystemState.return_value = [1, "ok", [
            [["/kuavo_arm_target_poses", ["/arm_driver"]],
             ["/camera/color/image_raw", ["/camera"]], ["/irrelevant", ["/other"]]],
            [["/robot_head_motion_data", ["/head_driver"]]],
            [["/arm_traj_change_mode", ["/arm_driver"]],
             ["/ik/two_arm_hand_pose_cmd_srv", ["/ik_solver"]],
             ["/unrelated_service", ["/other"]]],
        ]]
        master.getParam.side_effect = [[1, "ok", 40], [1, "ok", False]]
        proc = ("  sl local_address rem_address st\n"
                "  0: 00000000:22B7 00000000:0000 0A\n"  # 8887 LISTEN
                "  1: 0100007F:2C2F 00000000:0000 0A\n"  # 11311 LISTEN
                "  2: 00000000:0016 00000000:0000 0A\n"  # excluded SSH
                "  3: 00000000:22B7 00000000:0000 01\n")
        output = io.StringIO()
        with mock.patch("xmlrpc.client.ServerProxy", return_value=master):
            with mock.patch("socket.setdefaulttimeout") as set_timeout:
                with mock.patch("builtins.open", return_value=io.StringIO(proc)) as opened:
                    with mock.patch.dict("os.environ", {}, clear=True):
                        with contextlib.redirect_stdout(output):
                            exec(compile(probe.REMOTE_PROBE_SCRIPT, "<fixed_probe>", "exec"), {})
        result = json.loads(output.getvalue())
        set_timeout.assert_called_once_with(4)
        opened.assert_called_once_with("/proc/net/tcp", "r", encoding="ascii", errors="replace")
        self.assertTrue(result["ros_master"]["available"])
        self.assertTrue(result["required_services"]["/arm_traj_change_mode"]["registered"])
        self.assertEqual(set(result["parameters"]), {"/robot_version", "/use_sim_time"})
        self.assertEqual([call.args[1] for call in master.getParam.call_args_list],
                         ["/robot_version", "/use_sim_time"])
        self.assertNotIn("/irrelevant", result["topics"])
        self.assertNotIn("/unrelated_service", result["services"])
        self.assertIn("/other", result["nodes"])
        self.assertTrue(result["tcp_listeners"]["ports"]["8887"]["listening"])
        self.assertTrue(result["tcp_listeners"]["ports"]["11311"]["listening"])
        self.assertEqual(set(result["tcp_listeners"]["ports"]), {"8887", "11311"})
        self.assertFalse(result["ros_control_services_invoked"])
        self.assertFalse(result["robot_command_sent"])

    def test_remote_master_failure_leaves_required_registration_unknown(self):
        master = mock.Mock(spec=["getSystemState", "getParam"])
        master.getSystemState.side_effect = TimeoutError()
        master.getParam.side_effect = TimeoutError()
        output = io.StringIO()
        with mock.patch("xmlrpc.client.ServerProxy", return_value=master):
            with mock.patch("socket.setdefaulttimeout"):
                with mock.patch("builtins.open", side_effect=FileNotFoundError()):
                    with contextlib.redirect_stdout(output):
                        exec(compile(probe.REMOTE_PROBE_SCRIPT, "<fixed_probe>", "exec"), {})
        result = json.loads(output.getvalue())
        self.assertFalse(result["ros_master"]["available"])
        self.assertIsNone(result["required_services"]["/arm_traj_change_mode"]["registered"])
        self.assertIsNone(result["tcp_listeners"]["ports"]["8887"]["listening"])


if __name__ == "__main__":
    unittest.main()
