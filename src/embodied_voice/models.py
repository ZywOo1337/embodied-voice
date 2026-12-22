"""Task-independent contracts shared by adapters, policies and evaluation.

Candidate weights are supplied or calibrated evidence, never ASR confidence
invented from a language model. Ground truth is kept outside these contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Mapping


@dataclass(frozen=True)
class Effect:
    subject: str
    value: str
    relation: str = "at"


@dataclass(frozen=True)
class Intent:
    id: str
    effects: tuple[Effect, ...] = ()
    preserve: tuple[str, ...] = ()
    frame: str = "world"
    unknown: bool = False
    description: str = ""


@dataclass(frozen=True)
class Candidate:
    intent: Intent
    weight: float


@dataclass
class Scene:
    id: str
    version: int
    locations: dict[str, str]
    regions: tuple[str, ...]
    attributes: dict[str, dict[str, str]] = field(default_factory=dict)
    capacities: dict[str, int] = field(default_factory=dict)
    reliable: bool = True
    age_seconds: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("Scene version must be a positive integer")
        if not isinstance(self.reliable, bool):
            raise ValueError("Scene reliability must be a boolean")
        if (isinstance(self.age_seconds, bool) or not isinstance(self.age_seconds, (int, float))
                or not math.isfinite(self.age_seconds) or self.age_seconds < 0):
            raise ValueError("Scene age must be finite and nonnegative")
        if not self.id or len(set(self.regions)) != len(self.regions):
            raise ValueError("Scene id and unique region identifiers are required")
        if any(region not in self.regions for region in self.locations.values()):
            raise ValueError("Every observed object location must be a registered region")

    def copy(self) -> Scene:
        return replace(
            self,
            locations=dict(self.locations),
            attributes={key: dict(value) for key, value in self.attributes.items()},
            capacities=dict(self.capacities),
        )


@dataclass(frozen=True)
class Plan:
    id: str
    effects: tuple[Effect, ...]
    scene_version: int
    command_version: int = 1
    preserve: tuple[str, ...] = ()


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    family: str
    answers: Mapping[str, str]
    cost: float = 0.05


@dataclass(frozen=True)
class Decision:
    kind: str
    current_risk: float
    expected_risk: float
    plan: Plan | None = None
    question: Question | None = None
    reason: str = ""


def normalize(candidates: list[Candidate]) -> list[Candidate]:
    if not candidates:
        raise ValueError("At least one candidate, including unknown when needed, is required")
    ids = [candidate.intent.id for candidate in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Intent identifiers must be unique")
    if any(isinstance(c.weight, bool) or not isinstance(c.weight, (int, float))
           or not math.isfinite(c.weight) or c.weight < 0 for c in candidates):
        raise ValueError("Weights must be finite and nonnegative")
    total = sum(candidate.weight for candidate in candidates)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Total candidate mass must be finite and positive")
    return [replace(candidate, weight=candidate.weight / total) for candidate in candidates]


def plans_for(candidates: list[Candidate], scene: Scene, command_version: int = 1) -> list[Plan]:
    """Keep all candidate intent mass; merge only exactly equivalent plans."""
    plans: list[Plan] = []
    seen: set[tuple] = set()
    for candidate in candidates:
        intent = candidate.intent
        if intent.unknown or not intent.effects:
            continue
        key = (tuple(sorted((e.subject, e.relation, e.value) for e in intent.effects)), tuple(sorted(intent.preserve)))
        if key not in seen:
            seen.add(key)
            plans.append(Plan(intent.id, intent.effects, scene.version, command_version, intent.preserve))
    return plans
