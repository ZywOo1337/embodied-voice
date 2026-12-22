"""Generate potential-gain labels from independent task annotations.

The fixed grounder's original and ideally repaired task contracts are inputs.
This builder verifies contracts and computes labels; it does not infer the
private goal from clean ASR or claim that an actual repetition succeeded.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable, Mapping

from .gain import FEATURE_NAMES, feature_vector
from .loss import is_feasible, plan_loss
from .models import Effect, Intent, Plan, Scene


def _effects(payload) -> tuple[Effect, ...]:
    if not isinstance(payload, (list, tuple)) or not payload:
        raise ValueError("An annotated task requires nonempty effects")
    try:
        return tuple(Effect(**effect) for effect in payload)
    except (TypeError, KeyError) as error:
        raise ValueError("Invalid effect annotation") from error


def _plan(payload, scene: Scene) -> Plan:
    try:
        plan = Plan(payload["id"], _effects(payload["effects"]), payload["scene_version"],
                    payload.get("command_version", 1), tuple(payload.get("preserve", [])))
    except (TypeError, KeyError) as error:
        raise ValueError("Invalid annotated plan") from error
    if (isinstance(plan.scene_version, bool) or not isinstance(plan.scene_version, int)
            or plan.scene_version != scene.version):
        raise ValueError("Both counterfactual plans must use the same valid scene version")
    if isinstance(plan.command_version, bool) or not isinstance(plan.command_version, int) or plan.command_version < 1:
        raise ValueError("Invalid annotated command version")
    return plan


def build_records(raw_rows: Iterable[Mapping]) -> list[dict]:
    output = []
    seen = set()
    for raw in raw_rows:
        if not isinstance(raw, Mapping) or raw.get("schema_version") != 1:
            raise ValueError("Counterfactual annotations require schema_version=1")
        record_id, group_id = raw.get("id"), raw.get("group_id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise ValueError("Counterfactual record IDs must be unique nonempty strings")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("Counterfactual annotations require group_id")
        seen.add(record_id)
        metadata = raw.get("metadata", {})
        if (not isinstance(metadata, Mapping) or not isinstance(metadata.get("synthetic"), bool)
                or not isinstance(metadata.get("source"), str) or not metadata["source"]):
            raise ValueError("Counterfactual provenance requires synthetic and source")
        if not isinstance(raw.get("grounder_version"), str) or not raw["grounder_version"]:
            raise ValueError("Record the fixed grounder_version used for both plans")
        try:
            scene_data = dict(raw["scene"])
            scene_data["regions"] = tuple(scene_data["regions"])
            scene = Scene(**scene_data)
            target = raw["private_target"]
            intent = Intent(target["id"], _effects(target.get("effects")), tuple(target.get("preserve", [])),
                            target.get("frame", "world"), target.get("unknown", False), target.get("description", ""))
        except (KeyError, TypeError) as error:
            raise ValueError("Invalid independent scene or target annotation") from error
        target_plan = Plan("annotated_reference", intent.effects, scene.version, preserve=intent.preserve)
        if intent.unknown or not is_feasible(target_plan, scene):
            raise ValueError("Private target must be independently annotated, complete and feasible")
        original = _plan(raw["original_plan"], scene)
        repaired = _plan(raw["ideal_repaired_plan"], scene)
        if original.command_version != repaired.command_version:
            raise ValueError("A command revision cannot be mislabeled as same-intent speech repair")
        vector = feature_vector(raw["features"])
        before, after = plan_loss(original, intent, scene), plan_loss(repaired, intent, scene)
        row = {
            "features": dict(zip(FEATURE_NAMES, vector)),
            "potential_gain": before - after,
            "group_id": group_id,
            "metadata": dict(metadata),
            "raw_record_id": record_id,
            "label_provenance": {
                "kind": "independent_target_symbolic_contract_loss_difference",
                "grounder_version": raw["grounder_version"],
                "original_loss": before,
                "ideal_repaired_loss": after,
                "scope": "ideal_potential_not_observed_repetition_utility",
                "source_authenticity_independently_verified": False,
            },
        }
        for field in ("speaker_id", "session_id", "template_id"):
            if field in raw:
                row[field] = raw[field]
        output.append(row)
    if not output:
        raise ValueError("At least one annotated counterfactual is required")
    return output
