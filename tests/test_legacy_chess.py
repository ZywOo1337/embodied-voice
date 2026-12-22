import io
import json
from pathlib import Path
import pickle
import struct
import tempfile
import unittest

from embodied_voice.legacy_chess import (
    build_legacy_dry_run, decode_reply, encode_move,
)
from embodied_voice.models import Effect, Plan
from embodied_voice.scenarios import board_scene, sorting_scene


class _MaliciousReply:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (eval, ("__import__('pathlib').Path(" + repr(self.marker)
                       + ").write_text('executed')",))


class LegacyChessTests(unittest.TestCase):
    def setUp(self):
        self.scene = board_scene()
        self.plan = Plan("review", (Effect("blue_1", "r1c3"),), 1,
                         preserve=("yellow_1",))

    def test_move_matches_actual_four_field_protocol_using_python38_protocol(self):
        payload = encode_move(1, 3, 4)
        self.assertEqual(payload[:2], b"\x80\x04")
        self.assertEqual(pickle.loads(payload), ("move", 4, 1, 3))
        self.assertEqual(decode_reply(pickle.dumps("task_done", protocol=4))["reply"],
                         "task_done")

    def test_move_rejects_bool_noninteger_and_out_of_range_arguments(self):
        for value in (True, False, 0, 4, 1.0, "1", None):
            with self.subTest(row=value), self.assertRaises(ValueError):
                encode_move(value, 1)
            with self.subTest(col=value), self.assertRaises(ValueError):
                encode_move(1, value)
        for value in (True, False, 0, 5, 1.0, "1", None):
            with self.subTest(piece=value), self.assertRaises(ValueError):
                encode_move(1, 1, value)

    def test_task_done_never_becomes_physical_verification(self):
        result = decode_reply(pickle.dumps("task_done", protocol=4))
        self.assertEqual(result["status"], "controller_reported_done")
        self.assertTrue(result["controller_reported_done"])
        self.assertFalse(result["physical_verified"])
        self.assertFalse(result["retry_safe"])

    def test_shutdown_is_not_cancellation(self):
        result = decode_reply(pickle.dumps("server_shutting_down", protocol=4))
        self.assertEqual(result["status"], "controller_reported_shutdown")
        self.assertFalse(result["cancellation_confirmed"])
        self.assertFalse(result["physical_verified"])

    def test_known_failures_stay_unverified(self):
        for reply in ("grasp_failed", "place_failed", "position_error",
                      "invalid_command", "unknown_command", "format_error",
                      "server_error"):
            with self.subTest(reply=reply):
                result = decode_reply(pickle.dumps(reply, protocol=4))
                self.assertEqual(result["status"], "controller_reported_failure")
                self.assertFalse(result["controller_reported_done"])
                self.assertFalse(result["physical_verified"])

    def test_malicious_reduce_cannot_execute(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "must_not_exist"
            payload = pickle.dumps(_MaliciousReply(str(marker)), protocol=4)
            with self.assertRaises(ValueError):
                decode_reply(payload)
            self.assertFalse(marker.exists())

    def test_persistent_id_is_rejected(self):
        buffer = io.BytesIO()
        writer = pickle.Pickler(buffer, protocol=4)
        writer.persistent_id = lambda value: "external" if value == "task_done" else None
        writer.dump("task_done")
        with self.assertRaises(ValueError):
            decode_reply(buffer.getvalue())

    def test_extension_opcode_and_sparse_memo_are_rejected_before_unpickling(self):
        payloads = (
            b"\x80\x04\x82\x01.",  # EXT1 can use the global extension cache.
            b"\x80\x04\x8c\x09task_doner\xff\xff\xff\xff.",
        )
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                decode_reply(payload)

    def test_plain_string_protocol_versions_remain_compatible(self):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                result = decode_reply(pickle.dumps("task_done", protocol=protocol))
                self.assertEqual(result["reply"], "task_done")

    def test_incomplete_recv_fragments_and_trailing_data_are_rejected(self):
        payload = pickle.dumps("task_done", protocol=4)
        for length in range(len(payload)):
            with self.subTest(length=length), self.assertRaises(ValueError):
                decode_reply(payload[:length])
        for suffix in (b"x", b"\x00", pickle.dumps("server_error", protocol=4)):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                decode_reply(payload + suffix)
        # Even a FRAME that includes bytes following STOP must be rejected.
        framed = payload[:3] + struct.pack("<Q", len(payload) - 11 + 1) + payload[11:] + b"x"
        with self.assertRaises(ValueError):
            decode_reply(framed)

    def test_oversize_unknown_and_nonstring_responses_are_rejected(self):
        for payload in (b"x" * 1025, bytearray(b"x"), "task_done", None,
                        pickle.dumps("ok", protocol=4),
                        pickle.dumps(["task_done"], protocol=4),
                        pickle.dumps(b"task_done", protocol=4)):
            with self.subTest(payload=repr(payload)[:40]), self.assertRaises(ValueError):
                decode_reply(payload)

    def test_dry_run_keeps_source_transport_and_physical_effect_unbound(self):
        before = dict(self.scene.locations)
        report = build_legacy_dry_run(self.plan, self.scene, wire_piece_id=4)
        self.assertEqual(report["wire_tuple"], ["move", 4, 1, 3])
        self.assertEqual(pickle.loads(bytes.fromhex(report["wire_payload_hex"])),
                         ("move", 4, 1, 3))
        self.assertFalse(report["robot_command_sent"])
        self.assertEqual(report["transport"], {"binding": "unbound", "sender": None})
        self.assertEqual(report["source_identity"]["symbolic_subject"], "blue_1")
        self.assertIsNone(report["source_identity"]["physical_source"])
        self.assertEqual(report["source_identity"]["binding"], "unbound")
        self.assertTrue(report["piece_id_ignored_by_controller"])
        self.assertEqual(report["inventory_allocation"],
                         "controller_side_auto_slots_not_verified")
        self.assertFalse(report["physical_verified"])
        self.assertFalse(report["preserve_constraints_forwarded"])
        self.assertFalse(report["calibration_verified"])
        self.assertFalse(report["physical_feedback_verified"])
        self.assertFalse(report["idempotency_supported"])
        self.assertEqual(self.scene.locations, before)
        self.assertEqual(report["symbolic_projected_locations"]["blue_1"], "r1c3")
        json.dumps(report, allow_nan=False)

    def test_scene_age_reliability_and_versions_fail_closed(self):
        for age in (2.01, float("nan"), -1, True):
            scene = self.scene.copy()
            scene.age_seconds = age
            with self.subTest(age=age), self.assertRaises(ValueError):
                build_legacy_dry_run(self.plan, scene)
        self.scene.reliable = False
        with self.assertRaisesRegex(ValueError, "unreliable_scene"):
            build_legacy_dry_run(self.plan, self.scene)
        self.scene.reliable = True
        for version in (0, True, 1.0, 2):
            plan = Plan("old", self.plan.effects, version)
            with self.subTest(version=version), self.assertRaises(ValueError):
                build_legacy_dry_run(plan, self.scene)
        for version in (0, True, 1.0):
            plan = Plan("invalid", self.plan.effects, 1, command_version=version)
            with self.subTest(command_version=version), self.assertRaises(ValueError):
                build_legacy_dry_run(plan, self.scene)
        for maximum in (True, -1, float("inf"), "2"):
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                build_legacy_dry_run(self.plan, self.scene, max_scene_age=maximum)

    def test_unsupported_scenes_multiple_effects_and_destinations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported_scene"):
            build_legacy_dry_run(self.plan, sorting_scene())
        for effects in ((), (Effect("blue_1", "r1c1"), Effect("yellow_1", "r2c3"))):
            with self.subTest(effects=effects), self.assertRaises(ValueError):
                build_legacy_dry_run(Plan("many", effects, 1), self.scene)
        for target in ("supply", "r0c1", "r1c4", "r1c1\n", "left_zone", "R1C1"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                build_legacy_dry_run(Plan("bad", (Effect("blue_1", target),), 1), self.scene)
        scene = self.scene.copy()
        scene.regions = tuple(region for region in scene.regions if region != "r1c3")
        with self.assertRaisesRegex(ValueError, "unknown_region"):
            build_legacy_dry_run(self.plan, scene)

    def test_symbolic_constraints_are_checked_before_encoding(self):
        cases = (
            Plan("preserved", self.plan.effects, 1, preserve=("blue_1",)),
            Plan("unknown_preserve", self.plan.effects, 1, preserve=("ghost",)),
            Plan("occupied", (Effect("blue_1", "r2c2"),), 1),
            Plan("unknown_object", (Effect("ghost", "r1c1"),), 1),
            Plan("relation", (Effect("blue_1", "r1c1", "near"),), 1),
        )
        for plan in cases:
            with self.subTest(plan=plan.id), self.assertRaises(ValueError):
                build_legacy_dry_run(plan, self.scene)


if __name__ == "__main__":
    unittest.main()
