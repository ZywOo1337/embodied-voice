"""Review-only codec for the inspected legacy chess controller.

This module never opens a connection or imports robot code. A valid symbolic
projection is not a binding from an object id to the controller's physical
inventory. In particular, a ``task_done`` reply is not physical verification.
"""

from __future__ import annotations

import io
import math
import pickle
import pickletools
import re

from .loss import projected_locations
from .models import Plan, Scene


PICKLE_PROTOCOL = 4
MAX_REPLY_BYTES = 1024
_CELL = re.compile(r"r([123])c([123])\Z")
_ALLOWED_REPLIES = frozenset({
    "task_done", "grasp_failed", "place_failed", "position_error",
    "invalid_command", "unknown_command", "format_error", "server_error",
    "server_shutting_down",
})
_STRING_REPLY_OPCODES = frozenset({
    "PROTO", "FRAME", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE",
    "BINUNICODE8", "STRING", "BINSTRING", "SHORT_BINSTRING", "MEMOIZE",
    "PUT", "BINPUT", "LONG_BINPUT", "STOP",
})


def _integer_in_range(value: int, name: str, low: int, high: int) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}_must_be_integer_{low}_to_{high}")


def encode_move(row: int, col: int, wire_piece_id: int = 1) -> bytes:
    """Encode the reviewed four-field tuple; do not send it.

    ``wire_piece_id`` exists for legacy tuple compatibility. The inspected
    controller ignores it and chooses its own physical source slot.
    """
    _integer_in_range(row, "row", 1, 3)
    _integer_in_range(col, "col", 1, 3)
    _integer_in_range(wire_piece_id, "wire_piece_id", 1, 4)
    return pickle.dumps(("move", wire_piece_id, row, col), protocol=PICKLE_PROTOCOL)


class _ReplyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError("globals_are_forbidden")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent_ids_are_forbidden")


def decode_reply(payload: bytes) -> dict:
    """Decode one bounded, complete legacy response without trusting globals.

    This consumes an already assembled byte string. It does not solve TCP
    fragmentation, establish a connection, cancel motion, or verify an effect.
    """
    if type(payload) is not bytes:
        raise ValueError("reply_must_be_bytes")
    if not payload or len(payload) > MAX_REPLY_BYTES:
        raise ValueError("reply_size_out_of_bounds")
    try:
        # Unpickler can read ahead inside a FRAME. Inspect STOP independently
        # so extra bytes hidden in a frame cannot bypass the exact-size check.
        operations = list(pickletools.genops(payload))
        if not operations or operations[-1][0].name != "STOP":
            raise ValueError("incomplete_reply")
        if operations[-1][2] + 1 != len(payload):
            raise ValueError("trailing_reply_bytes")
        # Only a flat string is part of this protocol. Exclude reducers,
        # extension-cache lookups (which can bypass find_class), containers,
        # persistent references and sparse memo allocations before unpickling.
        for opcode, argument, _ in operations:
            if opcode.name not in _STRING_REPLY_OPCODES:
                raise ValueError("unsupported_reply_opcode")
            if opcode.name == "FRAME" and argument > len(payload):
                raise ValueError("oversized_reply_frame")
            if opcode.name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                if not 0 <= argument <= MAX_REPLY_BYTES:
                    raise ValueError("oversized_reply_memo_index")
        reply = _ReplyUnpickler(io.BytesIO(payload)).load()
    except (pickle.UnpicklingError, EOFError, ValueError, TypeError,
            OverflowError, UnicodeError, IndexError) as exc:
        raise ValueError("invalid_or_incomplete_reply") from exc
    if type(reply) is not str or reply not in _ALLOWED_REPLIES:
        raise ValueError("unknown_or_nonstring_reply")
    done = reply == "task_done"
    shutdown = reply == "server_shutting_down"
    return {
        "reply": reply,
        "status": ("controller_reported_done" if done else
                   "controller_reported_shutdown" if shutdown else
                   "controller_reported_failure"),
        "controller_reported_done": done,
        "physical_verified": False,
        "physical_completion": "unverified",
        "cancellation_confirmed": False,
        "retry_safe": False,
        "feedback_basis": "legacy_controller_reply_only",
    }


def build_legacy_dry_run(
    plan: Plan, scene: Scene, *, wire_piece_id: int = 1,
    max_scene_age: float = 2,
) -> dict:
    """Validate and describe a single board move without any robot action.

    The returned projection checks symbolic constraints only. Its subject is
    deliberately left unbound to a physical piece, and no sender is provided.
    A caller must compare command_version to its own current revision; this
    API has no independent current-command source.
    """
    if (isinstance(max_scene_age, bool)
            or not isinstance(max_scene_age, (int, float))
            or not math.isfinite(max_scene_age) or max_scene_age < 0):
        raise ValueError("max_scene_age_must_be_finite_and_nonnegative")
    if scene.reliable is not True:
        raise ValueError("unreliable_scene")
    if (isinstance(scene.age_seconds, bool)
            or not isinstance(scene.age_seconds, (int, float))
            or not math.isfinite(scene.age_seconds) or scene.age_seconds < 0
            or scene.age_seconds > max_scene_age):
        raise ValueError("stale_or_invalid_scene_age")
    if scene.id != "board":
        raise ValueError("unsupported_scene_only_board")
    if len(plan.effects) != 1:
        raise ValueError("unsupported_effect_count_requires_one")
    effect = plan.effects[0]
    if effect.relation != "at":
        raise ValueError("unsupported_relation")
    if not isinstance(effect.value, str):
        raise ValueError("unsupported_board_destination")
    cell = _CELL.fullmatch(effect.value)
    if cell is None:
        raise ValueError("unsupported_board_destination")

    # Includes positive integer versions, exact scene version, known objects
    # and regions, preserved objects, duplicate effects and target capacities.
    symbolic_after = projected_locations(plan, scene)
    row, col = (int(part) for part in cell.groups())
    payload = encode_move(row, col, wire_piece_id)
    return {
        "schema": "legacy_chess_dry_run_v1",
        "mode": "review_only_dry_run",
        "plan_id": plan.id,
        "scene_id": scene.id,
        "scene_version": scene.version,
        "command_version": plan.command_version,
        "command_revision_binding": "unbound_current_revision_not_supplied",
        "scene_age_seconds": scene.age_seconds,
        "max_scene_age_seconds": max_scene_age,
        "symbolic_projected_locations": symbolic_after,
        "wire_tuple": ["move", wire_piece_id, row, col],
        "wire_pickle_protocol": PICKLE_PROTOCOL,
        "wire_payload_hex": payload.hex(),
        "robot_command_sent": False,
        "transport": {"binding": "unbound", "sender": None},
        "source_identity": {
            "symbolic_subject": effect.subject,
            "symbolic_location": scene.locations[effect.subject],
            "binding": "unbound",
            "physical_source": None,
        },
        "piece_id_ignored_by_controller": True,
        "inventory_allocation": "controller_side_auto_slots_not_verified",
        "preserve_constraints": list(plan.preserve),
        "preserve_constraints_forwarded": False,
        "physical_preservation_verified": False,
        "calibration_verified": False,
        "physical_feedback_verified": False,
        "physical_verified": False,
        "controller_reply": None,
        "idempotency_supported": False,
        "concurrent_submission_supported": False,
        "retry_safe": False,
    }
