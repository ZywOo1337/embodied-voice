"""Versioned symbolic executor and an unbound robot contract exporter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import threading

from .loss import outcome_loss, projected_locations
from .models import Intent, Plan, Scene


@dataclass(frozen=True)
class ExecutionResult:
    request_id: str
    status: str
    before_version: int
    after_version: int
    mode: str = "symbolic_simulation"
    verified: bool = False
    error: str | None = None


class SymbolicExecutor:
    """No socket, ROS publisher, robot login or physical transport is used."""

    def __init__(self, scene: Scene, command_version: int = 1):
        if isinstance(command_version, bool) or not isinstance(command_version, int) or command_version < 1:
            raise ValueError("Command version must be a positive integer")
        self.scene = scene.copy()
        self.command_version = command_version
        self._cache: dict[str, tuple[str, ExecutionResult]] = {}
        self._lock = threading.RLock()
        self.applied_count = 0

    def revise(self, command_version: int) -> None:
        with self._lock:
            if (isinstance(command_version, bool) or not isinstance(command_version, int)
                    or command_version <= self.command_version):
                raise ValueError("Command revisions must increase")
            self.command_version = command_version

    def execute(self, plan: Plan, request_id: str, *, fault: str | None = None) -> ExecutionResult:
        if not request_id.strip():
            raise ValueError("request_id is required")
        if fault not in (None, "drop", "misplace"):
            raise ValueError("Unknown synthetic fault")
        fingerprint = hashlib.sha256(json.dumps(asdict(plan), sort_keys=True).encode()).hexdigest()
        with self._lock:
            if request_id in self._cache:
                previous, result = self._cache[request_id]
                if previous != fingerprint:
                    return ExecutionResult(request_id, "rejected", self.scene.version, self.scene.version, error="request_id_conflict")
                return result
            before = self.scene.copy()
            error: str | None = None
            if (isinstance(plan.command_version, bool) or not isinstance(plan.command_version, int)
                    or plan.command_version != self.command_version):
                error = "stale_command_version"
            elif (not isinstance(self.scene.reliable, bool) or not self.scene.reliable
                  or not isinstance(self.scene.age_seconds, (int, float))
                  or not math.isfinite(self.scene.age_seconds) or self.scene.age_seconds < 0
                  or self.scene.age_seconds > 2.0):
                error = "unreliable_or_stale_observation"
            else:
                try:
                    locations = projected_locations(plan, self.scene)
                except (ValueError, TypeError) as exc:
                    error = str(exc)
            if error is not None:
                result = ExecutionResult(request_id, "rejected", before.version, before.version, error=error)
            else:
                self.applied_count += 1
                if fault == "drop":
                    locations = dict(before.locations)
                elif fault == "misplace":
                    first = plan.effects[0]
                    locations[first.subject] = before.locations[first.subject]
                self.scene.locations = locations
                self.scene.version += 1
                self.scene.age_seconds = 0.0
                expected = Intent("expected", plan.effects, plan.preserve)
                verified = outcome_loss(before, self.scene, expected) == 0.0
                result = ExecutionResult(
                    request_id,
                    "succeeded" if verified else "failed",
                    before.version,
                    self.scene.version,
                    verified=verified,
                    error=None if verified else "postcondition_not_observed",
                )
            self._cache[request_id] = (fingerprint, result)
            return result


def export_robot_contract(plan: Plan, scene: Scene, output: str | Path) -> Path:
    """Export a reviewable abstract request. This is NOT the training TCP wire format."""
    projected_locations(plan, scene)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    contract = {
        "schema_version": 1,
        "transport_status": "UNBOUND_NO_ROBOT_COMMAND_SENT",
        "scene_id": scene.id,
        "plan": asdict(plan),
        "integration_required": [
            "Read chess_upper/reason.py and vision.py; read chess_lower/control.py",
            "Verify actual TCP framing, ACK, completion feedback and cancellation",
            "Map object/region IDs to validated poses and skills",
        ],
    }
    path.write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
