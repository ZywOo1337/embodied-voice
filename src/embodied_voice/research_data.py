"""Versioned synthetic counterfactual data computed from actual task-loss calls.

The fixed symbolic parser selects a public MAP hypothesis before repair, or MAP
within the question's ideal-answer partition after repair. Hidden intents enter
only annotation and frozen-case scoring. Nothing here is audio or robot data.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Mapping

from .gain_v2 import FEATURE_EXTRACTOR, FEATURE_NAMES_V2, LABEL_PROVENANCE_KIND, derive_features, feature_vector
from .loss import is_feasible, plan_loss
from .models import Candidate, Effect, Intent, Plan, Question, Scene, normalize
from .scenarios import Case, PrivateTruth, PublicInput, case_to_dict, symmetric_channel


GENERATOR_VERSION = "procedural_counterfactual_contracts_v2.1"
PARSER_VERSION = "fixed_public_hypothesis_map_v1"
DOMAINS = ("board", "sorting")
SPLITS = ("train", "calibration", "test")


def _plain(value):
    """Canonical JSON types keep audit checks stable before/after persistence."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


@dataclass(frozen=True)
class _Context:
    id: str
    family_id: str
    domain: str
    split: str
    pattern: str
    scene: Scene
    candidates: tuple[Candidate, ...]
    questions: tuple[Question, ...]
    target_counts: tuple[int, ...]


def fixed_map_plan(
    candidates: Iterable[Candidate], scene: Scene,
    *, question: Question | None = None, ideal_answer: str | None = None,
) -> Plan:
    """Fixed parser with no hidden target input; ties break on public intent ID."""
    data = normalize(list(candidates))
    if question is None:
        if ideal_answer is not None:
            raise ValueError("An ideal answer requires its public question partition")
    else:
        if not isinstance(ideal_answer, str) or not ideal_answer:
            raise ValueError("An ideally repaired parse requires an answer label")
        if any(candidate.intent.id not in question.answers for candidate in data):
            raise ValueError("Question must partition all hypotheses")
        data = [candidate for candidate in data if question.answers[candidate.intent.id] == ideal_answer]
        if not data or not any(candidate.weight > 0 for candidate in data):
            raise ValueError("Ideal answer selects no positive-mass public hypothesis")
    selected = min(data, key=lambda candidate: (-candidate.weight, candidate.intent.id)).intent
    return Plan(selected.id, selected.effects, scene.version, 1, selected.preserve)


def _scene(domain: str, family_id: str, rng: random.Random) -> tuple[Scene, tuple[str, ...], tuple[str, ...]]:
    # IDs and observed layouts vary by family; this is not an unseen-language or
    # open-object benchmark. At least four destinations allow compound effects.
    objects = tuple(f"{family_id}_object_{index}" for index in range(3))
    sources = tuple(f"{family_id}_source_{index}" for index in range(3))
    destinations = ("r1c1", "r1c3", "r3c1", "r3c3") if domain == "board" else ("left_zone", "right_zone", "rear_zone", "front_zone")
    destinations = tuple(rng.sample(list(destinations), len(destinations)))
    colours = rng.sample(["blue", "yellow", "red"], 3)
    scene = Scene(
        family_id, 1, dict(zip(objects, sources)), sources + destinations,
        attributes={obj: {"color": colour} for obj, colour in zip(objects, colours)},
        capacities={destination: 1 for destination in destinations} if domain == "board" else {},
    )
    return scene, objects, destinations


def _intent(label: str, effects: tuple[Effect, ...], preserve: tuple[str, ...] = (), frame: str = "world") -> Intent:
    return Intent(label, effects, preserve, frame, description=f"合成目标契约 {label}")


def _question(identifier: str, family: str, groups: list[str], candidates: tuple[Candidate, ...], rng: random.Random) -> Question:
    return Question(identifier, f"合成问题族{family}：请给出对应选项。", family,
                    {candidate.intent.id: group for candidate, group in zip(candidates, groups)},
                    # Independent simulated action-selection cost; derive_features
                    # never receives it as a numeric feature or label component.
                    round(rng.uniform(0.02, 0.12), 4))


def _family_contexts(domain: str, family_id: str, split: str, rng: random.Random) -> list[_Context]:
    scene, obj, dst = _scene(domain, family_id, rng)
    a, b, c = obj
    left, right, back, front = dst
    binary = rng.randint(5, 8)
    binary_counts = (binary, 10 - binary)
    four_counts = tuple(rng.sample([4, 3, 2, 1], 4))
    specs: list[tuple[str, tuple[Intent, ...], tuple[int, ...], list[tuple[str, list[str]]]]] = [
        ("destination", (_intent("h0", (Effect(a, left),)), _intent("h1", (Effect(a, right),))),
         binary_counts, [("destination_partition", ["left", "right"])]),
        ("object", (_intent("h0", (Effect(a, left),)), _intent("h1", (Effect(b, left),))),
         binary_counts, [("object_partition", ["object_a", "object_b"])]),
        ("preserve", (_intent("h0", (Effect(a, left),), (b,)),
                      _intent("h1", (Effect(a, left), Effect(b, right)))),
         binary_counts, [("preserve_partition", ["keep", "move"])]),
        ("frame", (_intent("h0", (Effect(a, left),), frame="robot"),
                   _intent("h1", (Effect(a, right),), frame="user")),
         binary_counts, [("frame_partition", ["robot", "user"])]),
        ("coupled_four", (_intent("h0", (Effect(a, left),), frame="robot"),
                          _intent("h1", (Effect(a, right),), frame="user"),
                          _intent("h2", (Effect(b, left),), frame="user"),
                          _intent("h3", (Effect(b, right),), frame="robot")),
         four_counts, [("object_partition", ["a", "a", "b", "b"]),
                       ("destination_partition", ["left", "right", "left", "right"]),
                       ("frame_partition", ["robot", "user", "user", "robot"])]),
        ("compound_effects", (_intent("h0", (Effect(a, left), Effect(b, right)), (c,)),
                              _intent("h1", (Effect(a, right), Effect(b, left)), (c,)),
                              _intent("h2", (Effect(a, back), Effect(b, front)), (c,))),
         (5, 3, 2), [("coarse_destination_partition", ["near", "near", "far"]),
                     ("first_object_destination", ["left", "right", "back"])]),
        ("action_equivalent", (_intent("h0", (Effect(a, left),), (b,), "robot"),
                               _intent("h1", (Effect(a, left),), (b,), "user")),
         binary_counts, [("wording_frame_partition", ["wording_a", "wording_b"])]),
        ("redundant_preserve", (_intent("h0", (Effect(a, left),), (b,)),
                                _intent("h1", (Effect(a, left),))),
         binary_counts, [("preserve_partition", ["explicit_keep", "implicit_unchanged"])]),
        # h0 and h2 have the same physical effect. For true h2, an ideal
        # frame answer removes h0, then fixed MAP chooses h1: actual loss calls
        # give a negative per-record label. It is not deleted or clamped.
        ("partial_partition_nonmonotone", (_intent("h0", (Effect(a, left),), frame="robot"),
                                            _intent("h1", (Effect(a, right),), frame="user"),
                                            _intent("h2", (Effect(a, left),), frame="user")),
         (5, 3, 2), [("frame_partition", ["robot", "user", "user"])]),
    ]
    contexts = []
    for pattern, intents, counts, partitions in specs:
        candidates = tuple(Candidate(intent, count / sum(counts)) for intent, count in zip(intents, counts))
        questions = []
        for index, (family, groups) in enumerate(partitions):
            questions.append(_question(f"{pattern}_partition_{index}", family, groups, candidates, rng))
        questions.append(_question(f"{pattern}_full", "full_goal_partition",
                                   [f"option_{index}" for index in range(len(intents))], candidates, rng))
        questions.append(_question(f"{pattern}_uninformative", "uninformative_partition",
                                   ["same" for _ in intents], candidates, rng))
        for candidate in candidates:
            target_plan = Plan(candidate.intent.id, candidate.intent.effects, scene.version, preserve=candidate.intent.preserve)
            if not is_feasible(target_plan, scene):
                raise AssertionError("Generator produced an infeasible private annotation")
        contexts.append(_Context(f"{family_id}_{pattern}", family_id, domain, split, pattern,
                                 scene, candidates, tuple(questions), counts))
    return contexts


def _contexts(seed: int, families_per_domain: int) -> list[_Context]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(families_per_domain, bool) or not isinstance(families_per_domain, int) or families_per_domain < 3:
        raise ValueError("families_per_domain must be an integer >= 3 for independent train/calibration/test families")
    result = []
    for domain_index, domain in enumerate(DOMAINS):
        family_rng = random.Random(seed + 100003 * domain_index)
        indices = list(range(families_per_domain))
        family_rng.shuffle(indices)
        held_count = max(1, families_per_domain // 4)
        test_indices = set(indices[:held_count])
        calibration_indices = set(indices[held_count:2 * held_count])
        for index in range(families_per_domain):
            split = "test" if index in test_indices else "calibration" if index in calibration_indices else "train"
            family_id = f"{domain}_scene_family_{index:03d}"
            rng = random.Random(seed * 1000003 + domain_index * 10007 + index * 101)
            result.extend(_family_contexts(domain, family_id, split, rng))
    return result


def _label_row(context: _Context, question: Question, target: Candidate, replicate: int) -> dict:
    # The hidden target selects only the independently authored ideal-answer
    # annotation. Both parser calls themselves see public candidates only.
    ideal_answer = question.answers[target.intent.id]
    original = fixed_map_plan(context.candidates, context.scene)
    repaired = fixed_map_plan(context.candidates, context.scene, question=question, ideal_answer=ideal_answer)
    original_loss = plan_loss(original, target.intent, context.scene)
    repaired_loss = plan_loss(repaired, target.intent, context.scene)
    features = derive_features(context.candidates, question, context.scene)
    feature_vector(features)
    return {
        "schema_version": 2,
        "id": f"{context.id}_{question.id}_{target.intent.id}_repeat_{replicate:02d}",
        "group_id": context.family_id, "scene_family_id": context.family_id,
        "template_family_id": context.family_id, "split": context.split,
        "features": features, "potential_gain": original_loss - repaired_loss,
        "metadata": {"synthetic": True, "source": GENERATOR_VERSION, "domain": context.domain,
                     "pattern": context.pattern, "question_family": question.family,
                     "replicate_index": replicate, "replicates_are_not_independent": True,
                     "asr_recorded": False, "robot_connected": False},
        "label_provenance": {
            "kind": LABEL_PROVENANCE_KIND, "grounder_version": PARSER_VERSION,
            "original_grounder_version": PARSER_VERSION, "ideal_repaired_grounder_version": PARSER_VERSION,
            "original_loss": original_loss, "ideal_repaired_loss": repaired_loss,
            "loss_function": "embodied_voice.loss.plan_loss",
            "feature_extractor": FEATURE_EXTRACTOR,
            "scope": "ideal_symbolic_repair_not_observed_repetition_or_net_utility",
            "source_authenticity_independently_verified": False,
        },
        # Audit-only annotations are never supplied to derive_features/score.
        "counterfactual_audit": _plain({
            "scene": asdict(context.scene),
            "public_candidates": [{"intent": asdict(item.intent), "weight": item.weight} for item in context.candidates],
            "public_question": asdict(question), "private_target": asdict(target.intent),
            "annotated_ideal_answer": ideal_answer, "original_plan": asdict(original),
            "ideal_repaired_plan": asdict(repaired),
        }),
    }


def generate_dataset(seed: int = 23, families_per_domain: int = 6) -> list[dict]:
    """Return loss-computed rows with preassigned, whole-family splits.

    A target is repeated according to its declared integer prior count. These
    repeats approximate the authored target mixture, not independent evidence.
    """
    rows = []
    for context in _contexts(seed, families_per_domain):
        for question in context.questions:
            for target, count in zip(context.candidates, context.target_counts):
                for replicate in range(count):
                    rows.append(_label_row(context, question, target, replicate))
    return rows


def split_dataset(rows: Iterable[Mapping]) -> dict[str, list[dict]]:
    """Honor a frozen split; reject any family/group shared across partitions."""
    output = {split: [] for split in SPLITS}
    seen_ids = set()
    group_splits: dict[tuple[str, str], str] = {}
    for source in rows:
        row = dict(source)
        split = row.get("split")
        if split not in output:
            raise ValueError("Research records require preassigned train/calibration/test split")
        if not isinstance(row.get("id"), str) or row["id"] in seen_ids:
            raise ValueError("Research record IDs must be unique strings")
        seen_ids.add(row["id"])
        feature_vector(row["features"])
        for field in ("group_id", "scene_family_id", "template_family_id"):
            value = row.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Research row lacks {field}")
            key = (field, value)
            if key in group_splits and group_splits[key] != split:
                raise ValueError(f"{field} crosses frozen splits: {value}")
            group_splits[key] = split
        output[split].append(row)
    if not all(output.values()):
        raise ValueError("All three frozen partitions must contain independent family groups")
    return output


def _decode_intent(data: Mapping) -> Intent:
    return Intent(data["id"], tuple(Effect(**item) for item in data["effects"]), tuple(data.get("preserve", ())),
                  data.get("frame", "world"), data.get("unknown", False), data.get("description", ""))


def audit_label(row: Mapping) -> dict:
    """Reconstruct parser outputs and task losses from an audit-only record."""
    audit = row["counterfactual_audit"]
    raw_scene = dict(audit["scene"])
    raw_scene["regions"] = tuple(raw_scene["regions"])
    scene = Scene(**raw_scene)
    candidates = tuple(Candidate(_decode_intent(item["intent"]), item["weight"]) for item in audit["public_candidates"])
    question = Question(**audit["public_question"])
    target = _decode_intent(audit["private_target"])
    original = fixed_map_plan(candidates, scene)
    repaired = fixed_map_plan(candidates, scene, question=question, ideal_answer=question.answers[target.id])
    before, after = plan_loss(original, target, scene), plan_loss(repaired, target, scene)
    derived = derive_features(candidates, question, scene)
    return {"original_loss": before, "ideal_repaired_loss": after, "potential_gain": before - after,
            "label_matches": row["potential_gain"] == before - after,
            "features_match": row["features"] == derived,
            "original_plan_matches": audit["original_plan"] == _plain(asdict(original)),
            "ideal_repaired_plan_matches": audit["ideal_repaired_plan"] == _plain(asdict(repaired))}


def generate_frozen_cases(
    seed: int = 23, families_per_domain: int = 6, split: str = "test",
    *, expand_target_weights: bool = False,
) -> list[Case]:
    """Return held-family symbolic cases; channels remain declared synthetic.

    Default gives one case per hidden goal, hence a goal-balanced stress suite.
    expand_target_weights reproduces the authored prior counts with repeats.
    """
    if split not in SPLITS:
        raise ValueError("Unknown frozen split")
    result = []
    for context in _contexts(seed, families_per_domain):
        if context.split != split:
            continue
        channels = {}
        for index, question in enumerate(context.questions):
            labels = sorted(set(question.answers.values()))
            error = (0.05, 0.20, 0.35)[index % 3] if len(labels) > 1 else 0.0
            channels[question.id] = symmetric_channel(labels, error, provenance="synthetic_declared_frozen_stress_channel")
        public = PublicInput(context.scene.copy(), list(context.candidates), list(context.questions), channels,
                             "合成候选契约，没有真实音频转写。", "synthetic_public_semantic_hypotheses_not_ASR_confidence",
                             {question.id: 2.0 + 0.5 * index for index, question in enumerate(context.questions)},
                             {})
        for target, count in zip(context.candidates, context.target_counts):
            for repeat in range(count if expand_target_weights else 1):
                metadata = {"synthetic": True, "source": GENERATOR_VERSION, "split": split,
                            "group_id": context.family_id, "scene_family_id": context.family_id,
                            "template_family_id": context.family_id, "domain": context.domain,
                            "pattern": context.pattern, "declared_prior_count": count,
                            "expanded_target_weights": expand_target_weights,
                            "independent_real_observation": False, "robot_connected": False}
                result.append(Case(f"{context.id}_{target.intent.id}_repeat_{repeat:02d}", public,
                                   PrivateTruth(target.intent.id), metadata))
    return result


def write_dataset(output_dir: str | Path, seed: int = 23, families_per_domain: int = 6) -> dict:
    """Write all rows, frozen partitions/cases and a reproducibility manifest.

    Exclusive file creation preserves any earlier generated artifact. Choose a
    new directory for another version instead of replacing a frozen test set.
    """
    root = Path(output_dir).expanduser().resolve()
    paths = {"all": root / "gain_records.synthetic.jsonl",
             **{split: root / f"gain_records.{split}.synthetic.jsonl" for split in SPLITS},
             "frozen_cases": root / "cases.frozen_test.synthetic.jsonl",
             "manifest": root / "dataset_manifest.json"}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Frozen research output exists: {path}")
    rows = generate_dataset(seed, families_per_domain)
    partitions = split_dataset(rows)
    cases = generate_frozen_cases(seed, families_per_domain)
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, records in {"all": rows, **partitions, "frozen_cases": [case_to_dict(case) for case in cases]}.items():
        payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in records)
        with paths[name].open("x", encoding="utf-8", newline="\n") as output:
            output.write(payload)
        hashes[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": 2, "generator_version": GENERATOR_VERSION, "parser_version": PARSER_VERSION,
        "feature_extractor": FEATURE_EXTRACTOR, "feature_names": list(FEATURE_NAMES_V2),
        "seed": seed, "families_per_domain": families_per_domain, "all_synthetic": True,
        "sample_count": len(rows), "frozen_case_count": len(cases),
        "split_counts": {split: len(records) for split, records in partitions.items()},
        "split_groups": {split: sorted({row["group_id"] for row in records}) for split, records in partitions.items()},
        "label_counts": dict(Counter(str(row["potential_gain"]) for row in rows)),
        "pattern_counts": dict(Counter(row["metadata"]["pattern"] for row in rows)),
        "paths": {name: str(path) for name, path in paths.items()}, "sha256": hashes,
        "test_policy": "frozen at generation; no test labels for training or hyperparameter selection",
        "independence": "whole procedural scene packs isolated; repeated annotations are not independent recordings",
        "scope": "symbolic loss-computation and pipeline validation only; not actual ASR, robotics, or open-task generalization",
    }
    with paths["manifest"].open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return manifest
