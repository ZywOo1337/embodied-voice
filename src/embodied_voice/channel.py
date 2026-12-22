"""Explicit conditional response channels.

Rows are true response meanings and columns are observed response meanings.
No confidence is inferred from question wording.  A declared synthetic matrix
is useful for mechanism checks; empirical matrices require recorded counts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping


def _label(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Response labels must be nonempty strings")
    return value


@dataclass(frozen=True)
class ResponseChannel:
    matrix: dict[str, dict[str, float]]
    provenance: str = "synthetic"

    def __post_init__(self) -> None:
        if not isinstance(self.matrix, Mapping) or not self.matrix:
            raise ValueError("A response channel requires at least one truth row")
        if not isinstance(self.provenance, str) or not self.provenance:
            raise ValueError("Channel provenance must be a nonempty string")
        copied: dict[str, dict[str, float]] = {}
        for truth, row in self.matrix.items():
            _label(truth)
            if not isinstance(row, Mapping) or not row:
                raise ValueError(f"Response row {truth!r} must not be empty")
            probabilities: dict[str, float] = {}
            for observed, raw in row.items():
                _label(observed)
                try:
                    probability = float(raw)
                except (TypeError, ValueError) as error:
                    raise ValueError("Channel probabilities must be numbers") from error
                if not math.isfinite(probability) or probability < 0:
                    raise ValueError("Channel probabilities must be finite and nonnegative")
                probabilities[observed] = probability
            total = math.fsum(probabilities.values())
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Response row {truth!r} sums to {total}, expected 1")
            # Remove only tolerated floating point sum drift, never arbitrary
            # non-probability input.  This also gives exact row normalization.
            copied[truth] = {key: value / total for key, value in probabilities.items()}
        object.__setattr__(self, "matrix", copied)

    @property
    def observations(self) -> tuple[str, ...]:
        return tuple(sorted({label for row in self.matrix.values() for label in row}))

    def likelihood(self, truth: str, observed: str) -> float:
        if truth not in self.matrix:
            raise ValueError(f"Channel has no true-response row for {truth!r}")
        return self.matrix[truth].get(observed, 0.0)

    @classmethod
    def from_counts(
        cls,
        counts: Mapping[str, Mapping[str, float]],
        *,
        alpha: float = 1.0,
        observation_labels: Iterable[str] | None = None,
        provenance: str = "empirical_counts",
    ) -> ResponseChannel:
        """Fit row frequencies with positive Laplace smoothing.

        ``observation_labels`` can register response classes not yet observed.
        Fitting happens on development/calibration records, not test labels.
        """
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Laplace alpha must be finite and strictly positive")
        if not isinstance(counts, Mapping) or not counts:
            raise ValueError("Counts require at least one true-response row")
        labels = set(observation_labels or ())
        for label in labels:
            _label(label)
        checked: dict[str, dict[str, float]] = {}
        for truth, row in counts.items():
            _label(truth)
            if not isinstance(row, Mapping):
                raise ValueError("Each count row must be a mapping")
            checked[truth] = {}
            for observed, raw in row.items():
                _label(observed)
                try:
                    count = float(raw)
                except (TypeError, ValueError) as error:
                    raise ValueError("Response counts must be numbers") from error
                if not math.isfinite(count) or count < 0:
                    raise ValueError("Response counts must be finite and nonnegative")
                checked[truth][observed] = count
                labels.add(observed)
        if not labels:
            raise ValueError("At least one observed-response label must be declared")
        matrix: dict[str, dict[str, float]] = {}
        for truth, row in checked.items():
            denominator = math.fsum(row.values()) + alpha * len(labels)
            if not math.isfinite(denominator):
                raise ValueError("Response count total overflowed")
            matrix[truth] = {
                observed: (row.get(observed, 0.0) + alpha) / denominator
                for observed in sorted(labels)
            }
        return cls(matrix, provenance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": {truth: dict(row) for truth, row in self.matrix.items()},
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ResponseChannel:
        if not isinstance(payload, Mapping) or "matrix" not in payload:
            raise ValueError("Serialized channel requires a matrix")
        return cls(payload["matrix"], payload.get("provenance", "synthetic"))
