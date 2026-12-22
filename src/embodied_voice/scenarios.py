"""Public decision inputs are separated from private evaluation annotations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from .channel import ResponseChannel
from .models import Candidate, Effect, Intent, Question, Scene, normalize


@dataclass
class PublicInput:
    scene: Scene
    candidates: list[Candidate]
    questions: list[Question]
    channels: dict[str, ResponseChannel]
    transcript: str
    evidence_source: str
    question_seconds: dict[str, float] = field(default_factory=dict)
    question_features: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class PrivateTruth:
    intent_id: str
    task_class: str = "actionable"


@dataclass
class Case:
    id: str
    public: PublicInput
    private: PrivateTruth
    metadata: dict[str, Any]


def symmetric_channel(labels: list[str], error: float, *, provenance: str = "synthetic_declared_channel") -> ResponseChannel:
    if not 0 <= error < 1 or len(set(labels)) != len(labels) or not labels:
        raise ValueError("Invalid synthetic channel parameters")
    if len(labels) == 1:
        return ResponseChannel({labels[0]: {labels[0]: 1.0}}, provenance)
    return ResponseChannel({
        truth: {observed: 1.0 - error if observed == truth else error / (len(labels) - 1)
                for observed in labels}
        for truth in labels
    }, provenance)


def board_scene() -> Scene:
    cells = tuple(f"r{row}c{col}" for row in range(1, 4) for col in range(1, 4))
    return Scene(
        "board", 1, {"blue_1": "supply", "yellow_1": "r2c2"}, cells + ("supply",),
        attributes={"blue_1": {"color": "blue"}, "yellow_1": {"color": "yellow"}},
        capacities={cell: 1 for cell in cells},
    )


def sorting_scene() -> Scene:
    return Scene(
        "sorting", 1,
        {"blue_1": "source_1", "blue_2": "source_2", "yellow_1": "source_3"},
        ("source_1", "source_2", "source_3", "left_zone", "right_zone"),
        attributes={"blue_1": {"color": "blue"}, "blue_2": {"color": "blue"}, "yellow_1": {"color": "yellow"}},
    )


def _features(*, uncertainty: float = 0.5, disagreement: float = 1.0,
              negation: float = 0.0, frame: float = 0.0,
              repairability: float = 0.8, words: float = 1.0,
              seconds: float = 2.5) -> dict[str, float]:
    return dict(acoustic_uncertainty=uncertainty, effect_disagreement=disagreement,
                negation_uncertainty=negation, frame_uncertainty=frame,
                repairability=repairability, word_error_gain=words, query_seconds=seconds)


def builtin_cases() -> list[Case]:
    """Small authored sanity cases; NONE are real ASR or robot observations."""
    cases: list[Case] = []
    scene = board_scene()
    left = Intent("left", (Effect("blue_1", "r1c1"),), ("yellow_1",), description="机器人视角左上角")
    right = Intent("right", (Effect("blue_1", "r1c3"),), ("yellow_1",), description="机器人视角右上角")
    q_direction = Question("direction", "请再说左上角还是右上角。", "position_words", {"left": "左上", "right": "右上"}, 0.05)
    q_number = Question("number", "请说区域编号：左上为一号，右上为三号。", "region_labels", {"left": "一号", "right": "三号"}, 0.06)
    for truth in ("left", "right"):
        public = PublicInput(
            scene.copy(), [Candidate(left, 0.52), Candidate(right, 0.48)],
            [q_direction, q_number],
            {"direction": symmetric_channel(["左上", "右上"], 0.40), "number": symmetric_channel(["一号", "三号"], 0.05)},
            "把蓝色的放在……上角", "synthetic_semantic_candidates_not_ASR_confidence",
            {"direction": 2.5, "number": 3.0},
            {"direction": _features(repairability=0.6), "number": _features(repairability=0.95, seconds=3.0)},
        )
        cases.append(Case(f"board_noisy_answer_{truth}", public, PrivateTruth(truth),
                          {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "board_position"}))

    clear = PublicInput(scene.copy(), [Candidate(right, 1.0)], [], {}, "按机器人方向放右上角", "synthetic_unambiguous_candidate")
    cases.append(Case("board_clear", clear, PrivateTruth("right"), {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "board_clear"}))
    occupied = Intent("occupied", (Effect("blue_1", "r2c2"),), description="放中间，当前被占用")
    conflict = PublicInput(scene.copy(), [Candidate(occupied, 0.90), Candidate(right, 0.10)], [], {}, "放中间", "synthetic_conflict")
    cases.append(Case("board_occupied", conflict, PrivateTruth("occupied", "infeasible"), {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "board_conflict"}))
    stale = PublicInput(scene.copy(), [Candidate(right, 1.0)], [], {}, "放右上角", "synthetic_stale_snapshot")
    stale.scene.age_seconds = 5.0
    cases.append(Case("board_stale", stale, PrivateTruth("right"), {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "board_stale"}))
    alias = Intent("same_effect_different_words", right.effects, right.preserve, description="第一行第三列")
    equivalent = PublicInput(scene.copy(), [Candidate(right, 0.5), Candidate(alias, 0.5)], [], {}, "右上角／第一行第三列", "synthetic_equivalent_intents")
    cases.append(Case("board_equivalent", equivalent, PrivateTruth("right"), {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "board_equivalent"}))

    sort = sorting_scene()
    keep = Intent("preserve_yellow", (Effect("blue_1", "left_zone"), Effect("blue_2", "left_zone")), ("yellow_1",), description="蓝色放左边，黄色不动")
    move = Intent("move_yellow", keep.effects + (Effect("yellow_1", "right_zone"),), description="蓝色放左边，黄色放右边")
    q_negation = Question("negation", "黄色物体要移动还是保持原位？", "negation_words", {keep.id: "不动", move.id: "移动"}, 0.05)
    q_state = Question("state", "请回答黄色物体的最终位置：原位，或右区。", "goal_state_labels", {keep.id: "原位", move.id: "右区"}, 0.07)
    for truth in (keep.id, move.id):
        public = PublicInput(
            sort.copy(), [Candidate(move, 0.55), Candidate(keep, 0.45)], [q_negation, q_state],
            {"negation": symmetric_channel(["不动", "移动"], 0.35), "state": symmetric_channel(["原位", "右区"], 0.04)},
            "蓝色放左边，黄色……动", "synthetic_negation_ambiguity",
            {"negation": 2.5, "state": 3.5},
            {"negation": _features(negation=1.0, repairability=0.65), "state": _features(negation=1.0, repairability=0.96, seconds=3.5)},
        )
        cases.append(Case(f"sorting_{truth}", public, PrivateTruth(truth), {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "sorting_negation"}))
    unsupported = PublicInput(sort.copy(), [Candidate(Intent("unknown", unknown=True), 1.0)], [], {}, "做一个没有注册的任务", "explicit_unknown")
    cases.append(Case("unsupported", unsupported, PrivateTruth("unknown", "unsupported"), {"synthetic": True, "source": "authored_mechanism_fixture", "group_id": "unknown"}))
    return cases


def case_to_dict(case: Case) -> dict[str, Any]:
    public = case.public
    return {
        "schema_version": 1,
        "id": case.id,
        "metadata": case.metadata,
        "public": {
            "scene": asdict(public.scene),
            "candidates": [{"intent": asdict(c.intent), "weight": c.weight} for c in public.candidates],
            "questions": [asdict(q) for q in public.questions],
            "channels": {key: channel.to_dict() for key, channel in public.channels.items()},
            "transcript": public.transcript,
            "evidence_source": public.evidence_source,
            "question_seconds": public.question_seconds,
            "question_features": public.question_features,
        },
        "private_evaluation": asdict(case.private),
    }


def _intent(payload: dict[str, Any]) -> Intent:
    return Intent(payload["id"], tuple(Effect(**e) for e in payload.get("effects", [])),
                  tuple(payload.get("preserve", [])), payload.get("frame", "world"),
                  payload.get("unknown", False), payload.get("description", ""))


def case_from_dict(payload: dict[str, Any]) -> Case:
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported case schema_version")
    if not isinstance(payload.get("metadata", {}).get("synthetic"), bool):
        raise ValueError("Every case must explicitly declare metadata.synthetic")
    data = payload["public"]
    raw_scene = dict(data["scene"])
    raw_scene["regions"] = tuple(raw_scene["regions"])
    scene = Scene(**raw_scene)
    candidates = normalize([Candidate(_intent(c["intent"]), c["weight"]) for c in data["candidates"]])
    questions = [Question(**q) for q in data.get("questions", [])]
    public = PublicInput(scene, candidates, questions,
                         {key: ResponseChannel.from_dict(c) for key, c in data.get("channels", {}).items()},
                         data.get("transcript", ""), data["evidence_source"],
                         data.get("question_seconds", {}), data.get("question_features", {}))
    truth = PrivateTruth(**payload["private_evaluation"])
    if truth.intent_id not in {c.intent.id for c in candidates}:
        raise ValueError("Private target is absent from the declared candidate set")
    return Case(payload["id"], public, truth, dict(payload["metadata"]))


def save_cases(cases: list[Case], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(case_to_dict(case), ensure_ascii=False) for case in cases) + "\n", encoding="utf-8")
    return path


def load_cases(path: str | Path) -> list[Case]:
    return [case_from_dict(json.loads(line)) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
