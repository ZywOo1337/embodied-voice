"""Exact public-candidate MAP repair potential for a non-learned control.

This is feasible only because the current symbolic hypothesis set and task
losses are finite and known. It is not an oracle over a private user target,
nor a claim that actual speech or physical effects can be computed exactly.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Mapping, Sequence

from .channel import ResponseChannel
from .loss import plan_loss
from .models import Candidate, Decision, Question, Scene, normalize
from .policy import choose
from .research_data import PARSER_VERSION, fixed_map_plan
from .semantic_policy import TIE_TOLERANCE, canonical_partition


def exact_question_potential(candidates: Sequence[Candidate], scene: Scene, question: Question) -> float:
    """Expected loss reduction under the declared public intent masses.

    Original/ideal parser and tie-breaking match research_data. For each public
    possible intent, its ideal answer selects a partition and a repaired MAP
    plan. The expectation uses no observed response or private truth.
    Question cost, duration and acoustic channel do not enter this score.
    """
    data = [item for item in normalize(list(candidates)) if item.weight > 0]
    canonical_partition(data, question)  # validates all active ideal labels
    original = fixed_map_plan(data, scene)
    repaired_by_answer = {
        answer: fixed_map_plan(data, scene, question=question, ideal_answer=answer)
        for answer in set(question.answers[item.intent.id] for item in data)
    }
    return math.fsum(
        item.weight * (
            plan_loss(original, item.intent, scene)
            - plan_loss(repaired_by_answer[question.answers[item.intent.id]], item.intent, scene)
        )
        for item in data
    )


def choose_exact_semantic(
    candidates: list[Candidate], scene: Scene, questions: list[Question],
    channels: Mapping[str, ResponseChannel], *, partition_limit: int | None = 1,
    command_version: int = 1, max_scene_age: float = 2.0, abstain_cost: float = 0.35,
) -> tuple[Decision, dict]:
    """Shortlist ideal partitions exactly, then evaluate actual noisy channels.

    Every wording in a retained partition is evaluated. Cutoff ties expand the
    actual budget and are reported. With None all partitions are kept; with 0
    clarification is disabled. Public scene guards run before potential work.
    """
    if partition_limit is not None and (isinstance(partition_limit, bool)
                                        or not isinstance(partition_limit, int) or partition_limit < 0):
        raise ValueError("partition_limit must be a nonnegative integer or None")
    started = perf_counter()
    settings = {"command_version": command_version, "max_scene_age": max_scene_age,
                "abstain_cost": abstain_cost}
    baseline = choose(candidates, scene, questions, channels, question_limit=0, **settings)
    diagnostics = {
        "model_type": "exact_public_candidate_map_potential",
        "parser_version": PARSER_VERSION,
        "selection_mode": "exact_semantic_partition_shortlist",
        "partition_limit_requested": partition_limit,
        "available_partition_count": None, "available_question_count": len(questions),
        "requested_partition_count": 0, "requested_question_count": 0,
        "actual_partition_count": 0, "actual_question_count": 0,
        "channel_evaluated_question_count": 0, "semantic_scored_question_count": 0,
        "semantic_assigned_question_count": 0,
        "selected_partition_ids": [], "selected_question_ids": [],
        "gain_scores": {}, "exact_scores": {}, "support": {},
        "unsupported_question_ids": [], "fallback": None, "requires_defer": False,
        "tie_extension_partition_count": 0, "evaluation_budget_expanded": False,
        "budget_scope": "semantic_partitions_all_retained_wordings_evaluated",
        "support_scope": "finite_declared_symbolic_candidates_and_known_plan_loss_only",
        "private_target_accessed": False, "partitions": [],
    }
    if baseline.kind == "reobserve":
        diagnostics.update(selection_mode="skipped_for_scene_guard", selection_skipped_reason=baseline.reason,
                           compute_seconds=perf_counter() - started)
        return baseline, diagnostics
    grouped = {}
    for question in questions:
        signature = canonical_partition(candidates, question)
        grouped.setdefault(signature, []).append(question)
    diagnostics["available_partition_count"] = len(grouped)
    if partition_limit == 0:
        diagnostics.update(selection_mode="clarification_disabled", compute_seconds=perf_counter() - started)
        return baseline, diagnostics
    # The ideal partition fully determines this MAP repair expectation. Compute
    # it once per partition, then assign the cached score to every wording.
    scores = {}
    partitions = []
    for index, signature in enumerate(sorted(grouped), 1):
        wordings = sorted(grouped[signature], key=lambda question: question.id)
        score = exact_question_potential(candidates, scene, wordings[0])
        scores.update({question.id: score for question in wordings})
        partitions.append({"partition_id": f"partition_{index:04d}",
                           "candidate_partition": [list(group) for group in signature],
                           "question_ids": [question.id for question in wordings], "score": score})
    ranked = sorted(partitions, key=lambda item: (-item["score"], item["candidate_partition"]))
    count = len(ranked) if partition_limit is None else min(partition_limit, len(ranked))
    requested = ranked[:count]
    retained = [item for item in ranked if item["score"] >= requested[-1]["score"] - TIE_TOLERANCE] if requested else []
    selected_ids = {question_id for item in retained for question_id in item["question_ids"]}
    selected = sorted((question for question in questions if question.id in selected_ids), key=lambda question: question.id)
    partition_ids = {item["partition_id"] for item in retained}
    for item in partitions:
        item["selected"] = item["partition_id"] in partition_ids
    requested_questions = sum(len(item["question_ids"]) for item in requested)
    diagnostics.update(
        available_partition_count=len(partitions), requested_partition_count=count,
        requested_question_count=requested_questions, actual_partition_count=len(retained),
        actual_question_count=len(selected), semantic_scored_question_count=len(partitions),
        semantic_assigned_question_count=len(scores),
        selected_partition_ids=sorted(partition_ids), selected_question_ids=sorted(selected_ids),
        gain_scores=scores, exact_scores=scores, partitions=partitions,
        tie_extension_partition_count=max(0, len(retained) - count),
        evaluation_budget_expanded=len(retained) > count or len(selected) > requested_questions,
    )
    if partition_limit is None:
        diagnostics["selection_mode"] = "explicit_full_scan"
    decision = choose(candidates, scene, selected, channels, **settings) if selected else baseline
    diagnostics["channel_evaluated_question_count"] = len(selected)
    diagnostics["compute_seconds"] = perf_counter() - started
    return decision, diagnostics
