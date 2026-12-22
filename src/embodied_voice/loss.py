"""Symbolic task consequences, not physical safety or learned vision truth."""

from __future__ import annotations

from collections import Counter

from .models import Intent, Plan, Scene


def projected_locations(plan: Plan, scene: Scene) -> dict[str, str]:
    for version in (scene.version, plan.scene_version, plan.command_version):
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("invalid_version")
    if plan.scene_version != scene.version:
        raise ValueError("stale_scene_version")
    if plan.command_version < 1:
        raise ValueError("invalid_command_version")
    result = dict(scene.locations)
    changed: set[str] = set()
    for effect in plan.effects:
        if effect.relation != "at":
            raise ValueError("unsupported_relation")
        if effect.subject not in result:
            raise ValueError("unknown_object")
        if effect.value not in scene.regions:
            raise ValueError("unknown_region")
        if effect.subject in changed:
            raise ValueError("duplicate_object_effect")
        if effect.subject in plan.preserve:
            raise ValueError("preserved_object_in_plan")
        changed.add(effect.subject)
        result[effect.subject] = effect.value
    if not plan.effects:
        raise ValueError("empty_plan")
    if any(obj not in scene.locations for obj in plan.preserve):
        raise ValueError("unknown_preserved_object")
    occupancy = Counter(result.values())
    for region, limit in scene.capacities.items():
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("invalid_region_capacity")
        if occupancy.get(region, 0) > limit:
            raise ValueError("occupied_target")
    return result


def is_feasible(plan: Plan, scene: Scene) -> bool:
    try:
        projected_locations(plan, scene)
        return True
    except (ValueError, TypeError):
        return False


def outcome_loss(before: Scene, after: Scene, intent: Intent) -> float:
    """Independent intent labels are passed here only during evaluation.

    Online callers instead average this loss over all public intent candidates.
    Unrequested object motion also counts as a task error.
    """
    if intent.unknown or not intent.effects:
        return 1.0
    if set(before.locations) != set(after.locations):
        return 1.0
    expected_objects: set[str] = set()
    for effect in intent.effects:
        if (effect.subject not in before.locations or effect.value not in before.regions
                or effect.relation != "at" or after.locations.get(effect.subject) != effect.value):
            return 1.0
        expected_objects.add(effect.subject)
    for obj in intent.preserve:
        if obj not in before.locations or after.locations.get(obj) != before.locations[obj]:
            return 1.0
    for obj, previous in before.locations.items():
        if obj not in expected_objects and after.locations.get(obj) != previous:
            return 1.0
    return 0.0


def plan_loss(plan: Plan, intent: Intent, scene: Scene) -> float:
    try:
        locations = projected_locations(plan, scene)
    except (ValueError, TypeError):
        return 1.0
    after = scene.copy()
    after.locations = locations
    return outcome_loss(scene, after, intent)
