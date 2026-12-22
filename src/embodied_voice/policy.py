"""One-step task-risk decisions with explicit noisy-response integration.

Candidate intent probabilities never get renormalized just because their plan
is physically infeasible.  Infeasibility changes available actions, not what
the user may have meant.  This module contains no robot network calls.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Mapping

from .channel import ResponseChannel
from .loss import is_feasible, plan_loss
from .models import Candidate, Decision, Plan, Question, Scene, normalize, plans_for


class ImpossibleObservationError(ValueError):
    """An observed response has zero likelihood under all active candidates."""


def _belief(candidates: list[Candidate]) -> list[Candidate]:
    result = normalize(candidates)
    total = math.fsum(candidate.weight for candidate in result)
    if not math.isfinite(total) or not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError("Candidate normalization did not produce a probability distribution")
    return result


def _cost(value: float, name: str) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _question(
    candidates: list[Candidate], question: Question, channel: ResponseChannel
) -> None:
    _cost(question.cost, "Question cost")
    if not question.id or not question.prompt or not question.family:
        raise ValueError("A question requires an id, prompt and family")
    for candidate in candidates:
        if candidate.weight <= 0:
            continue
        intent_id = candidate.intent.id
        if intent_id not in question.answers:
            raise ValueError(f"Question {question.id!r} has no answer for intent {intent_id!r}")
        truth = question.answers[intent_id]
        if truth not in channel.matrix:
            raise ValueError(f"Question {question.id!r} uses missing channel row {truth!r}")


def _update(
    candidates: list[Candidate],
    question: Question,
    observed: str,
    channel: ResponseChannel,
) -> list[Candidate]:
    logs: list[float] = []
    for candidate in candidates:
        if candidate.weight <= 0:
            logs.append(-math.inf)
            continue
        likelihood = channel.likelihood(question.answers[candidate.intent.id], observed)
        logs.append(
            math.log(candidate.weight) + math.log(likelihood)
            if likelihood > 0 else -math.inf
        )
    highest = max(logs)
    if highest == -math.inf:
        raise ImpossibleObservationError(
            f"Response {observed!r} is impossible for question {question.id!r}; "
            "keep the prior and acquire new evidence or revise the candidate set"
        )
    scaled = [math.exp(value - highest) for value in logs]
    denominator = math.fsum(scaled)
    # Retain every intent entry, including low/zero posterior entries. Empirical
    # channels fitted with positive smoothing permit later contrary evidence.
    return [replace(candidate, weight=value / denominator)
            for candidate, value in zip(candidates, scaled)]


def posterior(
    candidates: list[Candidate], question: Question,
    observed: str, channel: ResponseChannel,
) -> list[Candidate]:
    candidates = _belief(candidates)
    _question(candidates, question, channel)
    return _update(candidates, question, observed, channel)


def _terminal(
    candidates: list[Candidate], scene: Scene,
    command_version: int, abstain_cost: float,
) -> tuple[float, Plan | None]:
    best_risk = abstain_cost
    best_plan: Plan | None = None
    for plan in sorted(plans_for(candidates, scene, command_version), key=lambda p: p.id):
        if not is_feasible(plan, scene):
            continue
        losses = [plan_loss(plan, candidate.intent, scene) for candidate in candidates]
        if any(not math.isfinite(loss) or loss < 0 for loss in losses):
            raise ValueError("Task losses must be finite and nonnegative")
        risk = math.fsum(candidate.weight * loss for candidate, loss in zip(candidates, losses))
        # An exact tie does not justify converting deferral into execution.
        if risk < best_risk - 1e-12:
            best_risk, best_plan = risk, plan
    return best_risk, best_plan


def _question_risk(
    candidates: list[Candidate], scene: Scene, question: Question,
    channel: ResponseChannel, command_version: int, abstain_cost: float,
) -> float:
    _question(candidates, question, channel)
    probability_total = 0.0
    expected_risk = question.cost
    for observed in channel.observations:
        probability = math.fsum(
            candidate.weight * channel.likelihood(question.answers[candidate.intent.id], observed)
            for candidate in candidates if candidate.weight > 0
        )
        if probability <= 0:
            continue
        probability_total += probability
        updated = _update(candidates, question, observed, channel)
        terminal_risk, _ = _terminal(updated, scene, command_version, abstain_cost)
        expected_risk += probability * terminal_risk
    if not math.isclose(probability_total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Question response probabilities do not integrate to one")
    return expected_risk


def expected_question_risk(
    candidates: list[Candidate], scene: Scene, question: Question,
    channel: ResponseChannel, *, command_version: int = 1,
    abstain_cost: float = 0.35,
) -> float:
    """Expected best terminal loss after the observed answer, plus question cost."""
    _cost(abstain_cost, "Abstain cost")
    return _question_risk(_belief(candidates), scene, question, channel,
                          command_version, abstain_cost)


def choose(
    candidates: list[Candidate], scene: Scene,
    questions: list[Question], channels: Mapping[str, ResponseChannel], *,
    command_version: int = 1, max_scene_age: float = 2.0,
    abstain_cost: float = 0.35, gain_scores: Mapping[str, float] | None = None,
    question_limit: int | None = None,
) -> Decision:
    """Choose execute/ask/reobserve/defer using one-step expected task loss.

    Gain scores can shortlist questions under an explicit evaluation budget;
    they never replace the response-channel expectation or use private truth.
    When no limit is set all questions are evaluated regardless of gain scores.
    """
    _cost(abstain_cost, "Abstain cost")
    _cost(max_scene_age, "Maximum scene age")
    _cost(scene.age_seconds, "Scene age")
    if isinstance(command_version, bool) or not isinstance(command_version, int) or command_version < 1:
        raise ValueError("Command version must be a positive integer")
    if question_limit is not None and (
        isinstance(question_limit, bool) or not isinstance(question_limit, int) or question_limit < 0
    ):
        raise ValueError("Question limit must be a nonnegative integer or None")
    candidates = _belief(candidates)
    ids = [question.id for question in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Question ids must be unique")
    for question in questions:
        _cost(question.cost, "Question cost")
    if gain_scores is not None and any(not math.isfinite(value) for value in gain_scores.values()):
        raise ValueError("Gain shortlist scores must be finite")
    if not scene.reliable:
        return Decision("reobserve", abstain_cost, abstain_cost, reason="scene_unreliable")
    if scene.age_seconds > max_scene_age:
        return Decision("reobserve", abstain_cost, abstain_cost, reason="scene_stale")

    current_risk, plan = _terminal(candidates, scene, command_version, abstain_cost)
    reason = "minimum_expected_task_loss" if plan is not None else "uncertainty_exceeds_abstain_cost"
    if not any(is_feasible(p, scene) for p in plans_for(candidates, scene, command_version)):
        reason = "no_feasible_plan"
    best = Decision("execute" if plan is not None else "defer", current_risk,
                    current_risk, plan=plan, reason=reason)

    selected = list(questions)
    if question_limit is not None:
        if gain_scores is not None:
            selected.sort(key=lambda q: (-gain_scores.get(q.id, 0.0), q.id))
        selected = selected[:question_limit]
    for question in selected:
        if question.id not in channels:
            raise ValueError(f"No response channel configured for question {question.id!r}")
        risk = _question_risk(candidates, scene, question, channels[question.id],
                              command_version, abstain_cost)
        if risk < best.expected_risk - 1e-12:
            best = Decision("ask", current_risk, risk, question=question,
                            reason="question_expected_loss_plus_cost")
    return best
