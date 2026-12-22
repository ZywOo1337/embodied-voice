"""Learn *potential* task-loss reduction from counterfactual repair labels.

This small, dependency-free standardized ridge model is a research baseline.
Its score is neither an ASR confidence nor a probability of successful repair.
Actual re-listening utility must additionally integrate the response channel.
Only the explicit feature vector is accepted by ``score``: annotation targets,
object identifiers and complete training records cannot become model inputs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence


FEATURE_NAMES = (
    "acoustic_uncertainty",
    "effect_disagreement",
    "negation_uncertainty",
    "frame_uncertainty",
    "repairability",
    "word_error_gain",
    "query_seconds",
)
ARTIFACT_VERSION = 1
TARGET_SEMANTICS = "ideal_counterfactual_task_loss_before_minus_after_repair"


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def feature_vector(features: Mapping[str, Any] | Sequence[Any]) -> tuple[float, ...]:
    """Validate all feature names/values; reject unknown or annotation fields."""
    if isinstance(features, Mapping):
        missing = set(FEATURE_NAMES) - set(features)
        extra = set(features) - set(FEATURE_NAMES)
        if missing or extra:
            raise ValueError(
                f"Invalid features; missing={sorted(missing)}, unknown={sorted(str(x) for x in extra)}"
            )
        values = [features[name] for name in FEATURE_NAMES]
    elif isinstance(features, Sequence) and not isinstance(features, (str, bytes, bytearray)):
        values = list(features)
        if len(values) != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features, got {len(values)}")
    else:
        raise ValueError("Features must be a mapping or a numeric sequence")
    return tuple(_number(value, name) for name, value in zip(FEATURE_NAMES, values))


def _validated_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {index} must be an object")
        if "features" not in row or "potential_gain" not in row:
            raise ValueError(f"Row {index} requires features and potential_gain")
        vector = feature_vector(row["features"])
        label = _number(row["potential_gain"], f"Row {index} potential_gain")
        group = row.get("group_id")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"Row {index} requires a nonempty group_id")
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"Row {index} requires provenance metadata")
        if not isinstance(metadata.get("synthetic"), bool):
            raise ValueError(f"Row {index} metadata.synthetic must be an explicit boolean")
        if not isinstance(metadata.get("source"), str) or not metadata["source"].strip():
            raise ValueError(f"Row {index} metadata.source must be nonempty")
        normalized = dict(row)
        normalized["features"] = dict(zip(FEATURE_NAMES, vector))
        normalized["potential_gain"] = label
        normalized["metadata"] = dict(metadata)
        result.append(normalized)
    if not result:
        raise ValueError("At least one labelled row is required")
    return result


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read annotated records without treating synthetic data as recordings."""
    rows: list[dict[str, Any]] = []
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows.extend(_validated_rows([row]))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"{path.name}:{line_number}: {error}") from error
    if not rows:
        raise ValueError("The JSONL dataset is empty")
    return rows


def split_by_group(
    rows: Iterable[Mapping[str, Any]],
    test_fraction: float = 0.2,
    seed: int = 0,
    *,
    group_fields: Sequence[str] = ("group_id",),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split connected groups, never individual recordings or augmentations.

    By default ``group_id`` should identify the original recording/template
    family. Additional top-level fields (e.g. ``speaker_id``) can be supplied.
    Sharing *any* supplied identifier joins records into the same component.
    This also prevents indirect leakage through overlapping group relations.
    At least two independent components are needed for a meaningful split.
    """
    data = _validated_rows(rows)
    fraction = _number(test_fraction, "test_fraction")
    if not 0 < fraction < 1:
        raise ValueError("test_fraction must lie strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not group_fields or any(not isinstance(field, str) or not field for field in group_fields):
        raise ValueError("At least one valid group field is required")
    parent = list(range(len(data)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(data):
        for field in group_fields:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Each record needs nonempty group field {field!r}")
            key = (field, value)
            if key in seen:
                parent[find(index)] = find(seen[key])
            else:
                seen[key] = index
    groups: dict[int, list[int]] = {}
    for index in range(len(data)):
        groups.setdefault(find(index), []).append(index)
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("Need at least two independent groups; a within-group split would leak")
    random.Random(seed).shuffle(keys)
    holdout_count = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
    held_out = {index for key in keys[:holdout_count] for index in groups[key]}
    return (
        [row for index, row in enumerate(data) if index not in held_out],
        [row for index, row in enumerate(data) if index in held_out],
    )


def _solve(matrix: list[list[float]], rhs: list[float]) -> tuple[float, ...]:
    """Partial-pivot Gaussian elimination for the small ridge system."""
    size = len(rhs)
    augmented = [list(row) + [rhs[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda index: abs(augmented[index][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Singular training features; use a positive regularization")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                current - factor * selected
                for current, selected in zip(augmented[row], augmented[column])
            ]
    weights = tuple(row[-1] for row in augmented)
    if not all(math.isfinite(value) for value in weights):
        raise ValueError("The fitted weights are not finite")
    return weights


@dataclass(frozen=True)
class GainModel:
    weights: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    intercept: float
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        for name in ("weights", "means", "scales"):
            vector = getattr(self, name)
            if len(vector) != len(FEATURE_NAMES):
                raise ValueError(f"Model {name} has the wrong feature dimension")
            for value in vector:
                _number(value, f"Model {name}")
        if any(scale <= 0 for scale in self.scales):
            raise ValueError("Model scales must be positive")
        _number(self.intercept, "Model intercept")
        if not isinstance(self.metadata, dict):
            raise ValueError("Model metadata must be an object")

    def score(self, features: Mapping[str, Any] | Sequence[Any]) -> float:
        """Predict potential loss reduction; scores are not probabilities."""
        vector = feature_vector(features)
        result = self.intercept + sum(
            weight * ((value - mean) / scale)
            for weight, value, mean, scale in zip(self.weights, vector, self.means, self.scales)
        )
        if not math.isfinite(result):
            raise ValueError("Feature magnitude caused a non-finite score")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_version": ARTIFACT_VERSION,
            "model_type": "standardized_ridge_potential_gain",
            "feature_names": list(FEATURE_NAMES),
            "target_semantics": TARGET_SEMANTICS,
            "weights": list(self.weights),
            "means": list(self.means),
            "scales": list(self.scales),
            "intercept": self.intercept,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, artifact: Mapping[str, Any]) -> GainModel:
        if not isinstance(artifact, Mapping):
            raise ValueError("Gain artifact must be an object")
        if artifact.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError("Unsupported gain artifact version")
        if artifact.get("model_type") != "standardized_ridge_potential_gain":
            raise ValueError("Unsupported gain model type")
        if artifact.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("Gain artifact feature names/order differ from this implementation")
        if artifact.get("target_semantics") != TARGET_SEMANTICS:
            raise ValueError("Gain artifact has incompatible target semantics")
        try:
            return cls(
                tuple(_number(value, "weight") for value in artifact["weights"]),
                tuple(_number(value, "mean") for value in artifact["means"]),
                tuple(_number(value, "scale") for value in artifact["scales"]),
                _number(artifact["intercept"], "intercept"),
                dict(artifact["metadata"]),
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed gain artifact") from error

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> GainModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def train(
    rows: Iterable[Mapping[str, Any]],
    regularization: float = 1e-3,
    seed: int = 0,
) -> GainModel:
    """Fit mean-square loss plus ridge penalty, with train-only scaling."""
    data = _validated_rows(rows)
    penalty = _number(regularization, "regularization")
    if penalty < 0:
        raise ValueError("regularization must be nonnegative")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    vectors = [feature_vector(row["features"]) for row in data]
    labels = [row["potential_gain"] for row in data]
    count, dimension = len(data), len(FEATURE_NAMES)
    means = tuple(sum(vector[index] for vector in vectors) / count for index in range(dimension))
    scales = tuple(
        math.sqrt(sum((vector[index] - means[index]) ** 2 for vector in vectors) / count) or 1.0
        for index in range(dimension)
    )
    centered = [tuple((value - mean) / scale for value, mean, scale in zip(vector, means, scales)) for vector in vectors]
    intercept = sum(labels) / count
    gram = [
        [sum(vector[i] * vector[j] for vector in centered) / count + (penalty if i == j else 0.0)
         for j in range(dimension)]
        for i in range(dimension)
    ]
    rhs = [sum(vector[i] * (label - intercept) for vector, label in zip(centered, labels)) / count for i in range(dimension)]
    sources = Counter((row["metadata"]["source"], row["metadata"]["synthetic"]) for row in data)
    metadata = {
        "training_sample_count": count,
        "training_group_count": len({row["group_id"] for row in data}),
        "seed": seed,
        "regularization": penalty,
        "feature_names": list(FEATURE_NAMES),
        "all_synthetic": all(row["metadata"]["synthetic"] for row in data),
        "dataset_provenance": [
            {"source": source, "synthetic": synthetic, "sample_count": n}
            for (source, synthetic), n in sorted(sources.items())
        ],
        "target_description": "Ideal counterfactual repair potential, not observed real-listening utility",
    }
    return GainModel(_solve(gram, rhs), means, scales, intercept, metadata)


def evaluate(model: GainModel, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Report only regression sanity metrics, never robot-performance claims."""
    data = _validated_rows(rows)
    errors = [model.score(row["features"]) - row["potential_gain"] for row in data]
    synthetic = all(row["metadata"]["synthetic"] for row in data)
    return {
        "sample_count": len(data),
        "group_count": len({row["group_id"] for row in data}),
        "mean_squared_error": sum(error * error for error in errors) / len(errors),
        "mean_absolute_error": sum(abs(error) for error in errors) / len(errors),
        "all_synthetic": synthetic,
        "evidence_scope": "synthetic_fixture_only" if synthetic else "source_declared_labelled_records",
        "robot_or_asr_validation": False,
    }


def score(model: GainModel, features: Mapping[str, Any] | Sequence[Any]) -> float:
    return model.score(features)


def save(model: GainModel, path: str | Path) -> None:
    model.save(path)


def load(path: str | Path) -> GainModel:
    return GainModel.load(path)
