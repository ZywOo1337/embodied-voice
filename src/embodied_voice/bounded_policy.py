"""Certified one-step branch pruning using perfect-answer information bounds.

This implements an existing information-monotonicity argument, not new theory.
Only expensive *actual-channel* integrations may be skipped. Perfect-channel
bound calculations also cost work and are counted separately. No speedup or
physical safety follows from equivalence to the finite symbolic full scan.
"""

from __future__ import annotations

from dataclasses import replace
import math
from time import perf_counter
from typing import Any, Mapping

from .channel import ResponseChannel
from .models import Candidate, Decision, Question, Scene
from .policy import _belief, _question, _question_risk, choose
from .semantic_policy import canonical_partition


PRUNE_MARGIN = 1e-10
DECISION_TOLERANCE = 1e-12


def choose_bounded(
    candidates: list[Candidate], scene: Scene, questions: list[Question],
    channels: Mapping[str, ResponseChannel], *, command_version: int = 1,
    max_scene_age: float = 2.0, abstain_cost: float = 0.35,
) -> tuple[Decision, dict[str, Any]]:
    """Match full ``choose`` while pruning provably dominated noisy questions.

    The latent ideal answer Z partitions public hypotheses. Each configured
    channel generates observation O conditionally on Z; it is a garbling of Z.
    With the same finite actions/losses, perfect-answer Bayes risk plus question
    cost lower-bounds actual observation risk. The perfect risk is cached once
    per canonical partition. Strictly dominated lower bounds may be skipped;
    potentially tied questions remain evaluated. Decisions are reconstructed in
    original question order with choose's exact 1e-12 comparison convention.

    No hidden target, generated label, learned gain or test outcome is accepted.
    Stale/unreliable scene guards run before channel validation, as in choose.
    Every channel/ideal-label mapping is validated before any question pruning.
    """
    started = perf_counter()
    settings = {"command_version": command_version, "max_scene_age": max_scene_age,
                "abstain_cost": abstain_cost}
    # Match validation and scene/terminal tie behavior of the reference scan.
    # question_limit=0 does not integrate or inspect any actual channel matrix.
    baseline = choose(candidates, scene, questions, channels, question_limit=0, **settings)
    audit: dict[str, Any] = {
        "selection_mode": "perfect_information_bound_branch_pruning",
        "budget_scope": "certified_actual_channel_pruning_with_counted_perfect_channel_bounds",
        "available_question_count": len(questions),
        "available_partition_count": None,
        "requested_question_count": len(questions),
        "requested_partition_count": None,
        "actual_question_count": 0, "actual_partition_count": 0,
        "channel_evaluated_question_count": 0,
        "semantic_scored_question_count": 0,
        "perfect_channel_evaluated_partition_count": 0,
        "perfect_channel_observation_count": 0,
        "actual_channel_observation_count": 0,
        "total_response_risk_evaluation_count": 0,
        "selected_question_ids": [], "selected_partition_ids": [],
        "evaluated_question_ids": [], "pruned_question_ids": [],
        "processing_order": [], "partitions": [],
        "gain_scores": {}, "support": {}, "fallback": None,
        "lower_bounds": {}, "upper_bounds": {}, "actual_risks": {},
        "terminal_expected_risk": baseline.expected_risk,
        "certified_regret_upper_bound": 0.0,
        "full_scan_equivalent": True,
        "certification_scope": "same_finite_one_step_model_same_loss_actions_costs_and_numeric_ties",
        "physical_safety_or_real_performance_guarantee": False,
        "new_theory_claim": False, "speedup_claim": False,
        "prune_margin": PRUNE_MARGIN, "decision_tolerance": DECISION_TOLERANCE,
        "evaluation_budget_expanded": False,
    }
    if baseline.kind == "reobserve":
        audit["selection_mode"] = "skipped_for_scene_guard"
        audit["selection_skipped_reason"] = baseline.reason
        audit["selected_expected_risk"] = baseline.expected_risk
        audit["bound_compute_seconds"] = 0.0
        audit["actual_channel_compute_seconds"] = 0.0
        audit["compute_seconds"] = perf_counter() - started
        return baseline, audit

    belief = _belief(candidates)
    # This pass precedes all bounds/pruning: an invalid costly question cannot
    # disappear merely because its bound would exclude it from consideration.
    for question in questions:
        if question.id not in channels:
            raise ValueError(f"No response channel configured for question {question.id!r}")
        channel = channels[question.id]
        if not isinstance(channel, ResponseChannel):
            raise ValueError(f"Question {question.id!r} requires a ResponseChannel")
        # ResponseChannel stores a copied but mutable matrix. Revalidate rows
        # against accidental mutation before making a certification claim.
        ResponseChannel(channel.matrix, channel.provenance)
        _question(belief, question, channel)

    bound_started = perf_counter()
    cache: dict[tuple[tuple[str, ...], ...], tuple[str, float]] = {}
    signatures: dict[str, tuple[tuple[str, ...], ...]] = {}
    question_partitions: dict[str, str] = {}
    for question in questions:
        signature = canonical_partition(belief, question)
        signatures[question.id] = signature
        if signature not in cache:
            partition_id = f"partition_{len(cache) + 1:04d}"
            labels = sorted({question.answers[candidate.intent.id]
                             for candidate in belief if candidate.weight > 0})
            perfect = ResponseChannel({label: {label: 1.0} for label in labels},
                                      "synthetic_perfect_information_bound_only")
            risk = _question_risk(belief, scene, replace(question, cost=0.0), perfect,
                                  command_version, abstain_cost)
            if not math.isfinite(risk):
                raise ValueError("Perfect-information risk must remain finite")
            cache[signature] = (partition_id, risk)
            audit["perfect_channel_observation_count"] += len(labels)
            audit["partitions"].append({
                "partition_id": partition_id,
                "candidate_partition": [list(group) for group in signature],
                "perfect_channel_terminal_risk": risk,
                "question_ids": [],
            })
        partition_id, perfect_risk = cache[signature]
        question_partitions[question.id] = partition_id
        audit["partitions"][int(partition_id.rsplit("_", 1)[1]) - 1]["question_ids"].append(question.id)
        lower = perfect_risk + question.cost
        if not math.isfinite(lower):
            raise ValueError("Question lower bound overflowed finite arithmetic")
        audit["lower_bounds"][question.id] = lower
        upper = question.cost + abstain_cost
        audit["upper_bounds"][question.id] = upper if math.isfinite(upper) else None
    audit["bound_compute_seconds"] = perf_counter() - bound_started
    audit["available_partition_count"] = len(cache)
    audit["requested_partition_count"] = len(cache)
    audit["perfect_channel_evaluated_partition_count"] = len(cache)

    incumbent = baseline.expected_risk
    evaluated: set[str] = set()
    pruned: set[str] = set()
    actual_started = perf_counter()
    ordered = sorted(enumerate(questions), key=lambda pair: (audit["lower_bounds"][pair[1].id], pair[0]))
    for _, question in ordered:
        audit["processing_order"].append(question.id)
        bound = audit["lower_bounds"][question.id]
        if bound > incumbent + PRUNE_MARGIN:
            pruned.add(question.id)
            continue
        risk = _question_risk(belief, scene, question, channels[question.id],
                              command_version, abstain_cost)
        if not math.isfinite(risk):
            raise ValueError("Actual-channel question risk must remain finite")
        if risk < bound - PRUNE_MARGIN:
            raise RuntimeError("Actual risk violates its perfect-information lower bound")
        audit["actual_risks"][question.id] = risk
        evaluated.add(question.id)
        incumbent = min(incumbent, risk)
        audit["actual_channel_observation_count"] += len(channels[question.id].observations)
    audit["actual_channel_compute_seconds"] = perf_counter() - actual_started

    # Bound order is a computational choice, not a decision tie breaker.
    best = baseline
    for question in questions:
        if question.id not in evaluated:
            continue
        risk = audit["actual_risks"][question.id]
        if risk < best.expected_risk - DECISION_TOLERANCE:
            best = Decision("ask", baseline.current_risk, risk, question=question,
                            reason="question_expected_loss_plus_cost")
    audit["evaluated_question_ids"] = [question.id for question in questions if question.id in evaluated]
    audit["pruned_question_ids"] = [question.id for question in questions if question.id in pruned]
    audit["selected_question_ids"] = list(audit["evaluated_question_ids"])
    evaluated_partitions = {question_partitions[question_id] for question_id in evaluated}
    audit["selected_partition_ids"] = sorted(evaluated_partitions)
    audit["actual_partition_count"] = len(evaluated_partitions)
    audit["actual_question_count"] = len(evaluated)
    audit["channel_evaluated_question_count"] = len(evaluated)
    audit["total_response_risk_evaluation_count"] = len(evaluated) + len(cache)
    audit["selected_expected_risk"] = best.expected_risk
    audit["incumbent_expected_risk"] = incumbent
    audit["compute_seconds"] = perf_counter() - started
    return best, audit
