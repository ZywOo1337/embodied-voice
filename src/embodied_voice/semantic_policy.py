"""Semantic-partition shortlisting followed by ordinary noisy-channel risk.

The budget limits ideal semantic partitions. Every wording in a retained
partition is still evaluated against its own response channel and cost.
Out-of-support fallback and tied partitions can expand the actual work; all
counts are returned explicitly, without claiming a strict question budget.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .channel import ResponseChannel
from .gain_v2 import SemanticGainModel, derive_features
from .models import Candidate, Decision, Question, Scene, normalize
from .policy import choose


TIE_TOLERANCE = 1e-12


def _validate_options(partition_limit: int | None, ood_mode: str) -> None:
    if partition_limit is not None and (
        isinstance(partition_limit, bool) or not isinstance(partition_limit, int)
        or partition_limit < 0
    ):
        raise ValueError("partition_limit must be a nonnegative integer or None")
    if ood_mode not in {"full_scan", "defer"}:
        raise ValueError("ood_mode must be 'full_scan' or 'defer'")


def canonical_partition(candidates: Sequence[Candidate], question: Question) -> tuple[tuple[str, ...], ...]:
    """Ideal answer equivalence classes of positive-mass public candidate IDs.

    Renaming an answer label or changing wording cannot change this partition.
    Zero-mass hypotheses do not affect the current clarification decision.
    """
    groups: dict[str, list[str]] = {}
    for candidate in normalize(list(candidates)):
        if candidate.weight <= 0:
            continue
        intent_id = candidate.intent.id
        if not isinstance(intent_id, str) or not intent_id:
            raise ValueError("Public candidate IDs must be nonempty strings")
        answer = question.answers.get(intent_id)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Question {question.id!r} lacks an ideal answer for {intent_id!r}")
        groups.setdefault(answer, []).append(intent_id)
    return tuple(sorted(tuple(sorted(ids)) for ids in groups.values()))


def select_semantic_questions(
    candidates: Sequence[Candidate], scene: Scene, questions: Sequence[Question],
    model: SemanticGainModel, partition_limit: int | None = 1,
    ood_mode: str = "full_scan",
) -> tuple[list[Question], dict[str, Any]]:
    """Return selected wordings and a complete public-input selection audit.

    A partition limit of None explicitly scans every question. Zero disables
    clarification (including fallback). At a positive cutoff, score ties within
    1e-12 are retained. Any unsupported question causes a complete scan by
    default, or an empty selection marked for mandatory deferral in defer mode.
    The model's support check covers marginal feature ranges only.
    """
    _validate_options(partition_limit, ood_mode)
    normalized = normalize(list(candidates))
    ids = [question.id for question in questions]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Question IDs must be unique nonempty strings")
    grouped: dict[tuple[tuple[str, ...], ...], list[Question]] = {}
    scores: dict[str, float] = {}
    features: dict[str, dict[str, float]] = {}
    support: dict[str, dict[str, Any]] = {}
    for question in questions:
        signature = canonical_partition(normalized, question)
        grouped.setdefault(signature, []).append(question)
        vector = derive_features(normalized, question, scene)
        score = model.score(vector)
        if not math.isfinite(score):
            raise ValueError("Semantic model scores must be finite")
        features[question.id] = vector
        scores[question.id] = score
        support[question.id] = model.support_check(vector)
    partitions: list[dict[str, Any]] = []
    for index, signature in enumerate(sorted(grouped), 1):
        wordings = sorted(grouped[signature], key=lambda question: question.id)
        representative = wordings[0].id
        score = scores[representative]
        if any(abs(scores[question.id] - score) > TIE_TOLERANCE for question in wordings):
            raise ValueError("Equivalent ideal answer partitions must have equal semantic scores")
        partitions.append({
            "partition_id": f"partition_{index:04d}",
            "candidate_partition": [list(group) for group in signature],
            "question_ids": [question.id for question in wordings],
            "score": score, "features": features[representative],
            "supported": all(support[question.id]["supported"] for question in wordings),
        })
    ranked = sorted(partitions, key=lambda item: (-item["score"], item["candidate_partition"]))
    target_count = len(ranked) if partition_limit is None else min(partition_limit, len(ranked))
    requested = ranked[:target_count]
    selected = list(requested)
    fallback = None
    selection_mode = "semantic_partition_shortlist"
    unsupported = sorted(question_id for question_id, status in support.items() if not status["supported"])
    if partition_limit == 0:
        selected = []
        selection_mode = "clarification_disabled"
    elif partition_limit is None:
        selected = list(ranked)
        selection_mode = "explicit_full_scan"
    elif unsupported:
        if ood_mode == "full_scan":
            selected = list(ranked)
            fallback = "full_scan_due_to_unsupported_features"
            selection_mode = "ood_full_scan"
        else:
            selected = []
            fallback = "defer_due_to_unsupported_features"
            selection_mode = "ood_defer"
    elif requested:
        cutoff = requested[-1]["score"]
        selected = [item for item in ranked if item["score"] >= cutoff - TIE_TOLERANCE]
    selected_partition_ids = {item["partition_id"] for item in selected}
    selected_question_ids = {question_id for item in selected for question_id in item["question_ids"]}
    selected_questions = sorted((question for question in questions if question.id in selected_question_ids),
                                key=lambda question: question.id)
    requested_questions = sum(len(item["question_ids"]) for item in requested)
    for item in partitions:
        item["selected"] = item["partition_id"] in selected_partition_ids
    actual_partitions, actual_questions = len(selected), len(selected_questions)
    diagnostics = {
        "model_type": "semantic_only_ridge_potential_gain",
        "selection_mode": selection_mode,
        "partition_limit_requested": partition_limit,
        "ood_mode": ood_mode,
        "available_partition_count": len(partitions),
        "available_question_count": len(questions),
        "requested_partition_count": target_count,
        "requested_question_count": requested_questions,
        "actual_partition_count": actual_partitions,
        "actual_question_count": actual_questions,
        "channel_evaluated_question_count": 0,
        "semantic_scored_question_count": len(scores),
        "selected_partition_ids": sorted(selected_partition_ids),
        "selected_question_ids": sorted(selected_question_ids),
        "gain_scores": scores,
        "support": support,
        "unsupported_question_ids": unsupported,
        "fallback": fallback,
        "requires_defer": fallback == "defer_due_to_unsupported_features",
        "tie_extension_partition_count": (
            max(0, actual_partitions - target_count) if fallback is None else 0
        ),
        "evaluation_budget_expanded": actual_partitions > target_count or actual_questions > requested_questions,
        "budget_scope": "semantic_partitions_all_retained_wordings_evaluated",
        "support_scope": "observed_marginal_ranges_only_not_joint_distribution_guarantee",
        "partitions": partitions,
    }
    return selected_questions, diagnostics


def choose_semantic(
    candidates: list[Candidate], scene: Scene, questions: list[Question],
    channels: Mapping[str, ResponseChannel], model: SemanticGainModel, *,
    partition_limit: int | None = 1, ood_mode: str = "full_scan",
    command_version: int = 1, max_scene_age: float = 2.0, abstain_cost: float = 0.35,
) -> tuple[Decision, dict[str, Any]]:
    """Shortlist publicly, then integrate every retained wording's own channel.

    Scene safety guards run first. No private target or evaluation annotation is
    accepted. OOD defer mode overrides even a currently executable plan, whereas
    stale/unreliable scenes retain the ordinary reobserve decision.
    """
    _validate_options(partition_limit, ood_mode)
    settings = {"command_version": command_version, "max_scene_age": max_scene_age,
                "abstain_cost": abstain_cost}
    # Zero question budget validates ordinary public contracts and obtains the
    # no-clarification baseline without accessing any response-channel matrix.
    baseline = choose(candidates, scene, questions, channels, question_limit=0, **settings)
    if baseline.kind == "reobserve":
        return baseline, {
            "selection_mode": "skipped_for_scene_guard",
            "selection_skipped_reason": baseline.reason,
            "partition_limit_requested": partition_limit, "ood_mode": ood_mode,
            "available_partition_count": None, "available_question_count": len(questions),
            "requested_partition_count": partition_limit, "requested_question_count": None,
            "actual_partition_count": 0, "actual_question_count": 0,
            "channel_evaluated_question_count": 0, "semantic_scored_question_count": 0,
            "selected_partition_ids": [], "selected_question_ids": [],
            "gain_scores": {}, "support": {}, "unsupported_question_ids": [],
            "fallback": None, "requires_defer": False, "partitions": [],
            "tie_extension_partition_count": 0, "evaluation_budget_expanded": False,
            "budget_scope": "semantic_partitions_all_retained_wordings_evaluated",
        }
    selected, diagnostics = select_semantic_questions(
        candidates, scene, questions, model, partition_limit=partition_limit, ood_mode=ood_mode,
    )
    if diagnostics["requires_defer"]:
        return Decision("defer", baseline.current_risk, abstain_cost,
                        reason="semantic_gain_outside_training_support"), diagnostics
    if not selected:
        return baseline, diagnostics
    decision = choose(candidates, scene, selected, channels, **settings)
    diagnostics["channel_evaluated_question_count"] = len(selected)
    return decision, diagnostics
