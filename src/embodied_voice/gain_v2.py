"""Semantic-only potential-gain baseline with explicit training-support checks.

Public hypotheses and a question's ideal answer partition produce features.
Costs, acoustic response channels, private targets and observed repair success
are deliberately absent. A potential score is not actual clarification utility.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

from .gain import _solve
from .models import Candidate, Intent, Question, Scene, normalize


FEATURE_NAMES_V2 = (
    "effect_disagreement",
    "object_ambiguity",
    "destination_ambiguity",
    "negation_uncertainty",
    "frame_uncertainty",
    "semantic_entropy",
)
ARTIFACT_VERSION = 2
MODEL_TYPE = "semantic_only_ridge_potential_gain"
TARGET_SEMANTICS = "ideal_counterfactual_task_loss_before_minus_after_repair"
LABEL_PROVENANCE_KIND = "independent_target_symbolic_contract_loss_difference"
FEATURE_EXTRACTOR = "public_hypothesis_ideal_answer_partition_v2"


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def feature_vector(features: Mapping[str, Any] | Sequence[Any]) -> tuple[float, ...]:
    """Accept exactly the six public semantic features, never a full record.

    An annotation/private-target key, cost, query time or repairability key is
    rejected even if all required semantic feature keys are also present.
    """
    if isinstance(features, Mapping):
        missing = set(FEATURE_NAMES_V2) - set(features)
        extra = set(features) - set(FEATURE_NAMES_V2)
        if missing or extra:
            raise ValueError(
                f"Invalid v2 features; missing={sorted(missing)}, "
                f"unknown={sorted(str(key) for key in extra)}"
            )
        values = [features[name] for name in FEATURE_NAMES_V2]
    elif isinstance(features, Sequence) and not isinstance(features, (str, bytes, bytearray)):
        values = list(features)
        if len(values) != len(FEATURE_NAMES_V2):
            raise ValueError(f"Expected {len(FEATURE_NAMES_V2)} v2 features, got {len(values)}")
    else:
        raise ValueError("Features must be an exact semantic mapping or numeric sequence")
    vector = tuple(_number(value, name) for name, value in zip(FEATURE_NAMES_V2, values))
    if any(value < 0 or value > 1 for value in vector):
        raise ValueError("Semantic v2 features must lie in [0, 1]")
    return vector


def _consequence(intent: Intent, scene: Scene) -> tuple:
    """Public symbolic contract signature; does not test a hidden target."""
    if intent.unknown:
        return ("unknown",)
    locations = dict(scene.locations)
    unsupported = []
    for effect in intent.effects:
        if effect.relation == "at":
            locations[effect.subject] = effect.value
        else:
            unsupported.append((effect.subject, effect.relation, effect.value))
    # Preserve constraints are part of the task contract, including a requirement
    # to retain an object that happens already to be in the predicted final state.
    return (
        "known", tuple(sorted(locations.items())), tuple(sorted(unsupported)),
        tuple(sorted(set(intent.preserve))),
    )


def _entropy(masses: Iterable[float]) -> float:
    return -sum(mass * math.log2(mass) for mass in masses if mass > 0)


def derive_features(
    candidates: Sequence[Candidate], question: Question, scene: Scene,
) -> dict[str, float]:
    """Derive six features from public hypotheses and ideal answer partitions.

    ``candidates`` contains normalized-or-unnormalized public hypothesis masses.
    ``question.answers`` must label every positive-mass hypothesis. The labels
    describe hypothesized ideal answers, NOT a recorded answer or its channel
    probability. Their spelling/IDs are irrelevant; only equality matters.
    Scene locations are used to compare symbolic consequences. No hypotheses
    are discarded for being currently infeasible.

    Five features sum 2*p_i*p_j for separated hypothesis pairs with respectively
    different consequences, acted objects, common-object destinations, preserve
    constraints, or frames. Frame difference must also change consequences.
    ``semantic_entropy`` is ideal mutual information between the consequence
    contract and answer partition, divided by log2(max(2, contract count)).
    All features lie in [0,1]. Identical ideal partitions yield identical features
    regardless of wording, cost, duration, scene age, or response-channel errors.
    """
    data = [candidate for candidate in normalize(list(candidates)) if candidate.weight > 0]
    if not isinstance(question.answers, Mapping):
        raise ValueError("Question answers must define a public hypothesis partition")
    labels: list[str] = []
    for candidate in data:
        label = question.answers.get(candidate.intent.id)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Question lacks a nonempty ideal answer for {candidate.intent.id!r}")
        labels.append(label)
    signatures = [_consequence(candidate.intent, scene) for candidate in data]
    features = dict.fromkeys(FEATURE_NAMES_V2, 0.0)
    for i, first in enumerate(data):
        first_effects = {
            effect.subject: (effect.relation, effect.value) for effect in first.intent.effects
        }
        for j in range(i + 1, len(data)):
            second = data[j]
            if labels[i] == labels[j] or signatures[i] == signatures[j]:
                continue
            mass = 2 * first.weight * second.weight
            features["effect_disagreement"] += mass
            second_effects = {
                effect.subject: (effect.relation, effect.value) for effect in second.intent.effects
            }
            if set(first_effects) != set(second_effects):
                features["object_ambiguity"] += mass
            if any(first_effects[key] != second_effects[key] for key in first_effects.keys() & second_effects.keys()):
                features["destination_ambiguity"] += mass
            if set(first.intent.preserve) != set(second.intent.preserve):
                features["negation_uncertainty"] += mass
            if first.intent.frame != second.intent.frame:
                features["frame_uncertainty"] += mass
    contracts: dict[tuple, float] = defaultdict(float)
    by_answer: dict[str, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
    for candidate, answer, signature in zip(data, labels, signatures):
        contracts[signature] += candidate.weight
        by_answer[answer][signature] += candidate.weight
    conditional = 0.0
    for masses in by_answer.values():
        total = sum(masses.values())
        conditional += total * _entropy(value / total for value in masses.values())
    information = _entropy(contracts.values()) - conditional
    features["semantic_entropy"] = information / math.log2(max(2, len(contracts)))
    # Limit numerical roundoff only, never transform an estimated model score.
    return {name: min(1.0, max(0.0, features[name])) for name in FEATURE_NAMES_V2}


def _validated_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {index} must be an object")
        if "features" not in row or "potential_gain" not in row:
            raise ValueError(f"Row {index} requires features and potential_gain")
        vector = feature_vector(row["features"])
        label = _number(row["potential_gain"], f"Row {index} potential_gain")
        group = row.get("group_id")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"Row {index} requires nonempty group_id")
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping) or not isinstance(metadata.get("synthetic"), bool):
            raise ValueError(f"Row {index} requires metadata.synthetic boolean")
        if not isinstance(metadata.get("source"), str) or not metadata["source"].strip():
            raise ValueError(f"Row {index} requires metadata.source")
        provenance = row.get("label_provenance")
        if not isinstance(provenance, Mapping) or provenance.get("kind") != LABEL_PROVENANCE_KIND:
            raise ValueError(f"Row {index} requires independently computed task-loss label provenance")
        before = _number(provenance.get("original_loss"), f"Row {index} original_loss")
        after = _number(provenance.get("ideal_repaired_loss"), f"Row {index} ideal_repaired_loss")
        if not math.isclose(label, before - after, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Row {index} potential_gain differs from recorded loss difference")
        record = dict(row)
        record.update(features=dict(zip(FEATURE_NAMES_V2, vector)), potential_gain=label,
                      metadata=dict(metadata), label_provenance=dict(provenance))
        data.append(record)
    if not data:
        raise ValueError("At least one labelled row is required")
    return data


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []
    path = Path(path)
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            data.extend(_validated_rows([json.loads(line)]))
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path.name}:{line_number}: {error}") from error
    if not data:
        raise ValueError("The JSONL dataset is empty")
    return data


def split_by_group(
    rows: Iterable[Mapping[str, Any]], test_fraction: float = 0.2, seed: int = 0,
    *, group_fields: Sequence[str] = ("group_id",),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split connected groups; overlapping speaker/session IDs remain together."""
    data = _validated_rows(rows)
    fraction = _number(test_fraction, "test_fraction")
    if not 0 < fraction < 1:
        raise ValueError("test_fraction must be strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not group_fields or any(not isinstance(field, str) or not field for field in group_fields):
        raise ValueError("At least one nonempty group field is required")
    parents = list(range(len(data)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(data):
        for field in group_fields:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Each row needs nonempty group field {field!r}")
            key = (field, value)
            if key in seen:
                parents[find(index)] = find(seen[key])
            seen[key] = index
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(data)):
        components[find(index)].append(index)
    keys = sorted(components)
    if len(keys) < 2:
        raise ValueError("Need at least two independent groups; within-group split would leak")
    random.Random(seed).shuffle(keys)
    count = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
    held = {index for key in keys[:count] for index in components[key]}
    return ([row for index, row in enumerate(data) if index not in held],
            [row for index, row in enumerate(data) if index in held])


@dataclass(frozen=True)
class SemanticGainModel:
    weights: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    intercept: float
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        for name in ("weights", "means", "scales"):
            vector = getattr(self, name)
            if len(vector) != len(FEATURE_NAMES_V2):
                raise ValueError(f"Model {name} has wrong semantic feature dimension")
            for value in vector:
                _number(value, f"Model {name}")
        if any(value <= 0 for value in self.scales):
            raise ValueError("Model scales must be positive")
        _number(self.intercept, "Model intercept")
        if not isinstance(self.metadata, dict):
            raise ValueError("Model metadata must be an object")
        bounds = self.metadata.get("training_feature_bounds")
        if bounds is not None:
            if not isinstance(bounds, Mapping) or set(bounds) != set(FEATURE_NAMES_V2):
                raise ValueError("Training support bounds must name all semantic features")
            for name in FEATURE_NAMES_V2:
                bound = bounds[name]
                if not isinstance(bound, Mapping) or set(bound) != {"min", "max"}:
                    raise ValueError(f"Malformed training bounds for {name}")
                low, high = _number(bound["min"], name), _number(bound["max"], name)
                if not 0 <= low <= high <= 1:
                    raise ValueError(f"Invalid training bounds for {name}")

    @classmethod
    def train(cls, rows: Iterable[Mapping[str, Any]], regularization: float = 1e-3,
              seed: int = 0) -> SemanticGainModel:
        return train(rows, regularization=regularization, seed=seed)

    def support_check(self, features: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
        """Check observed marginal ranges, not a calibrated joint OOD detector."""
        vector = feature_vector(features)
        bounds = self.metadata.get("training_feature_bounds")
        if not bounds:
            return {"supported": False, "bounds_available": False,
                    "reason": "missing_training_bounds", "out_of_range": {}}
        outside = {}
        for name, value in zip(FEATURE_NAMES_V2, vector):
            low, high = bounds[name]["min"], bounds[name]["max"]
            if value < low - 1e-9 or value > high + 1e-9:
                outside[name] = {"value": value, "min": low, "max": high}
        return {"supported": not outside, "bounds_available": True,
                "reason": "within_marginal_training_ranges" if not outside else "outside_training_ranges",
                "out_of_range": outside}

    def score(self, features: Mapping[str, Any] | Sequence[Any], *, require_support: bool = False) -> float:
        """Predict unbounded potential gain, retaining negative estimates.

        Call support_check before pruning. Diagnostic extrapolation is allowed
        unless require_support=True; no value is clipped into an invented gain.
        """
        vector = feature_vector(features)
        if require_support:
            support = self.support_check(vector)
            if not support["supported"]:
                raise ValueError(f"Unsupported semantic gain input: {support['reason']}")
        value = self.intercept + sum(
            weight * ((item - mean) / scale)
            for weight, item, mean, scale in zip(self.weights, vector, self.means, self.scales)
        )
        if not math.isfinite(value):
            raise ValueError("Non-finite semantic gain score")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {"artifact_version": ARTIFACT_VERSION, "model_type": MODEL_TYPE,
                "feature_names": list(FEATURE_NAMES_V2), "target_semantics": TARGET_SEMANTICS,
                "weights": list(self.weights), "means": list(self.means), "scales": list(self.scales),
                "intercept": self.intercept, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, artifact: Mapping[str, Any]) -> SemanticGainModel:
        if not isinstance(artifact, Mapping):
            raise ValueError("Semantic gain artifact must be an object")
        if artifact.get("artifact_version") != ARTIFACT_VERSION or artifact.get("model_type") != MODEL_TYPE:
            raise ValueError("Unsupported semantic gain artifact version/type; legacy artifacts cannot be loaded")
        if artifact.get("feature_names") != list(FEATURE_NAMES_V2):
            raise ValueError("Semantic artifact feature names/order differ")
        if artifact.get("target_semantics") != TARGET_SEMANTICS:
            raise ValueError("Semantic artifact target semantics differ")
        try:
            return cls(tuple(_number(value, "weight") for value in artifact["weights"]),
                       tuple(_number(value, "mean") for value in artifact["means"]),
                       tuple(_number(value, "scale") for value in artifact["scales"]),
                       _number(artifact["intercept"], "intercept"), dict(artifact["metadata"]))
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed semantic gain artifact") from error

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2,
                                   sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SemanticGainModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def train(rows: Iterable[Mapping[str, Any]], regularization: float = 1e-3,
          seed: int = 0) -> SemanticGainModel:
    """Fit independent loss-difference labels with train-only standardization."""
    data = _validated_rows(rows)
    penalty = _number(regularization, "regularization")
    if penalty < 0:
        raise ValueError("regularization must be nonnegative")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    vectors = [feature_vector(row["features"]) for row in data]
    labels = [row["potential_gain"] for row in data]
    count, dimension = len(data), len(FEATURE_NAMES_V2)
    means = tuple(sum(row[i] for row in vectors) / count for i in range(dimension))
    scales = tuple(math.sqrt(sum((row[i] - means[i]) ** 2 for row in vectors) / count) or 1.0
                   for i in range(dimension))
    centered = [tuple((item - mean) / scale for item, mean, scale in zip(row, means, scales))
                for row in vectors]
    intercept = sum(labels) / count
    gram = [[sum(row[i] * row[j] for row in centered) / count + (penalty if i == j else 0.0)
             for j in range(dimension)] for i in range(dimension)]
    rhs = [sum(row[i] * (label - intercept) for row, label in zip(centered, labels)) / count
           for i in range(dimension)]
    sources = Counter((row["metadata"]["source"], row["metadata"]["synthetic"]) for row in data)
    metadata = {
        "training_sample_count": count,
        "training_group_count": len({row["group_id"] for row in data}),
        "training_group_ids": sorted({row["group_id"] for row in data}),
        "seed": seed, "regularization": penalty,
        "feature_extractor": FEATURE_EXTRACTOR,
        "training_feature_bounds": {
            name: {"min": min(row[i] for row in vectors), "max": max(row[i] for row in vectors)}
            for i, name in enumerate(FEATURE_NAMES_V2)
        },
        "all_synthetic": all(row["metadata"]["synthetic"] for row in data),
        "dataset_provenance": [{"source": source, "synthetic": synthetic, "sample_count": n}
                               for (source, synthetic), n in sorted(sources.items())],
        "label_provenance": {"kind": LABEL_PROVENANCE_KIND,
                             "loss_difference_checked": True,
                             "source_authenticity_independently_verified": False},
        "label_range": {"min": min(labels), "max": max(labels)},
        "target_description": "Ideal symbolic task-loss reduction; not acoustic repair success or net utility",
        "support_scope": "observed_marginal_ranges_only_not_joint_distribution_guarantee",
    }
    return SemanticGainModel(_solve(gram, rhs), means, scales, intercept, metadata)


def evaluate(model: SemanticGainModel, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    data = _validated_rows(rows)
    errors = [model.score(row["features"]) - row["potential_gain"] for row in data]
    supported = sum(model.support_check(row["features"])["supported"] for row in data)
    synthetic = all(row["metadata"]["synthetic"] for row in data)
    return {"sample_count": len(data), "group_count": len({row["group_id"] for row in data}),
            "mean_squared_error": sum(error * error for error in errors) / len(errors),
            "mean_absolute_error": sum(abs(error) for error in errors) / len(errors),
            "supported_sample_count": supported, "unsupported_sample_count": len(data) - supported,
            "all_synthetic": synthetic,
            "evidence_scope": "synthetic_fixture_only" if synthetic else "source_declared_labelled_records",
            "robot_or_asr_validation": False}


def load(path: str | Path) -> SemanticGainModel:
    return SemanticGainModel.load(path)
