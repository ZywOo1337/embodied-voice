"""Controlled symbolic replay, with private labels isolated from decisions.

The bundled cases, response matrices and question durations are authored
synthetic fixtures. This harness checks mechanisms and reproducibility; it
does not establish real speech, physical robot performance or paper rankings.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
import random
from time import perf_counter
from typing import Any, Iterable

from .channel import ResponseChannel
from .execution import SymbolicExecutor
from .gain import GainModel
from .gain_v2 import SemanticGainModel
from .loss import is_feasible, outcome_loss
from .models import Candidate, Decision, Plan, Question, Scene, normalize
from .policy import ImpossibleObservationError, choose, posterior
from .scenarios import Case


POLICIES = ("top1", "fixed", "ideal_channel", "consequence")
FIXED_TRIGGER_RISK = 0.15
CAVEATS = [
    "Bundled episodes, priors and response channels are authored synthetic mechanism fixtures.",
    "Question time is declared fixture duration, not measured speech or robot latency; physical motion time is unavailable.",
    "The static replay assumes no scene motion during dialogue; no new camera observation is fabricated.",
    "An initially stale or unreliable scene exits needs_observation instead of being silently refreshed.",
    "Comparators are engineering controls, not full reproductions of PARDON, MIGU, RefGuard or other papers.",
    "Real audio, held-out speaker data and physical robot outcomes are required before research performance claims.",
    "The ideal_channel control changes question planning only; actual sampling and posterior updates retain the actual channel.",
]


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return result


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _stable_seed(*parts: Any) -> int:
    """Length-delimited stable keys, independent of Python hash randomization."""
    digest = hashlib.sha256()
    for part in parts:
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:16], "big")


def _candidate_weights(candidates: list[Candidate]) -> dict[str, float]:
    return {candidate.intent.id: candidate.weight for candidate in candidates}


def _top1(candidates: list[Candidate], scene: Scene) -> Decision:
    """Never replace an infeasible top interpretation with a convenient one."""
    if not scene.reliable or scene.age_seconds > 2.0:
        return choose(candidates, scene, [], {})
    candidate = max(candidates, key=lambda item: item.weight)
    intent = candidate.intent
    if intent.unknown or not intent.effects:
        return Decision("defer", 1.0, 1.0, reason="top1_unknown_or_unsupported")
    plan = Plan(intent.id, intent.effects, scene.version, preserve=intent.preserve)
    if not is_feasible(plan, scene):
        return Decision("defer", 1.0, 1.0, reason="top1_target_infeasible_without_substitution")
    # The top1 control deliberately ignores residual semantic uncertainty.
    return Decision("execute", 1.0 - candidate.weight, 1.0 - candidate.weight,
                    plan=plan, reason="greedy_top1_engineering_control")


def _planning_channels(
    policy: str, candidates: list[Candidate], questions: list[Question],
    actual: dict[str, ResponseChannel],
) -> dict[str, ResponseChannel]:
    if policy != "ideal_channel":
        return actual
    result = {}
    for question in questions:
        labels = sorted({question.answers[c.intent.id] for c in candidates if c.weight > 0})
        result[question.id] = ResponseChannel(
            {label: {label: 1.0} for label in labels},
            "synthetic_ideal_planning_ablation_only",
        )
    return result


def _sample_observation(
    case: Case, question: Question, channel: ResponseChannel,
    episode_seed: int, occurrence: int,
) -> str:
    """Private truth enters only the environment response sampler."""
    truth_meaning = question.answers[case.private.intent_id]
    if truth_meaning not in channel.matrix:
        raise ValueError("Private response meaning has no declared actual channel")
    rng = random.Random(_stable_seed(episode_seed, case.id, question.id, occurrence))
    uniform = rng.random()
    cumulative = 0.0
    labels = sorted(channel.matrix[truth_meaning])
    for observed in labels:
        cumulative += channel.likelihood(truth_meaning, observed)
        if uniform < cumulative:
            return observed
    return labels[-1]  # Tolerated floating-point row-sum drift only.


def _decide(
    policy: str, candidates: list[Candidate], scene: Scene,
    questions: list[Question], actual_channels: dict[str, ResponseChannel],
    gain_scores: dict[str, float] | None, question_limit: int | None,
) -> Decision:
    """Public-only boundary. No Case or private annotation is accepted here."""
    if policy == "top1":
        return _top1(candidates, scene)
    if policy == "fixed":
        terminal = choose(candidates, scene, [], {})
        if terminal.kind == "reobserve":
            return terminal
        if terminal.current_risk > FIXED_TRIGGER_RISK and questions:
            return Decision("ask", terminal.current_risk, terminal.current_risk,
                            question=questions[0], reason="fixed_first_question_engineering_control")
        return terminal
    channels = _planning_channels(policy, candidates, questions, actual_channels)
    return choose(candidates, scene, questions, channels,
                  gain_scores=gain_scores, question_limit=question_limit)


def run_episode(
    case: Case,
    *,
    policy: str = "consequence",
    seed: int = 0,
    budget_seconds: float = 6.0,
    max_turns: int = 3,
    gain_model: GainModel | None = None,
    question_limit: int | None = None,
    semantic_gain_model: SemanticGainModel | None = None,
    partition_limit: int = 1,
    ood_mode: str = "full_scan",
) -> dict[str, Any]:
    """Run one static symbolic interaction; return JSON-serializable evidence.

    ``max_turns`` limits question rounds, not the final execution decision.
    Private target labels are read only when sampling answers or scoring the
    final state. The measured ``compute_seconds`` includes harness computation,
    not playback, real user response time or physical actuation.
    """
    started = perf_counter()
    if policy not in (*POLICIES, "semantic_gain", "semantic_exact", "bounded"):
        raise ValueError(f"Unknown policy {policy!r}; expected one of {POLICIES}")
    if policy == "semantic_gain" and semantic_gain_model is None:
        raise ValueError("semantic_gain policy requires a v2 semantic model")
    if semantic_gain_model is not None and gain_model is not None:
        raise ValueError("Legacy and semantic gain models must be evaluated separately")
    _integer(seed, "seed")
    _integer(max_turns, "max_turns")
    if question_limit is not None:
        _integer(question_limit, "question_limit")
    budget = _finite_nonnegative(budget_seconds, "budget_seconds")
    if not isinstance(case.metadata.get("synthetic"), bool):
        raise ValueError("Each case must explicitly declare metadata.synthetic")
    if not isinstance(case.metadata.get("source"), str) or not case.metadata["source"]:
        raise ValueError("Each case must declare a provenance source")
    public = case.public
    scene = public.scene.copy()
    before = scene.copy()
    candidates = normalize(list(public.candidates))
    initial_candidates = list(candidates)
    executor = SymbolicExecutor(scene)
    durations = {}
    for question in public.questions:
        if question.id not in public.question_seconds:
            raise ValueError(f"Question {question.id!r} requires an explicit fixture duration")
        durations[question.id] = _finite_nonnegative(public.question_seconds[question.id], "question_seconds")
        if question.id not in public.channels:
            raise ValueError(f"Question {question.id!r} requires an actual response channel")
    elapsed = 0.0
    asked = 0
    occurrences: dict[str, int] = {}
    trace: list[dict[str, Any]] = []
    execution = None
    terminal_kind = "defer"
    terminal_reason = "question_round_limit"

    for turn in range(max_turns + 1):
        remaining = max(0.0, budget - elapsed)
        available = ([question for question in public.questions
                      if durations[question.id] <= remaining + 1e-12]
                     if asked < max_turns else [])
        gains = None
        if (gain_model is not None and question_limit is not None
                and policy in ("consequence", "ideal_channel")):
            gains = {}
            for question in available:
                if question.id not in public.question_features:
                    raise ValueError(f"Question {question.id!r} has no public gain features")
                gains[question.id] = gain_model.score(public.question_features[question.id])
        semantic_audit = None
        if policy == "bounded":
            from .bounded_policy import choose_bounded
            decision, semantic_audit = choose_bounded(candidates, executor.scene, available, public.channels)
        elif policy == "semantic_exact":
            from .exact_potential import choose_exact_semantic
            decision, semantic_audit = choose_exact_semantic(
                candidates, executor.scene, available, public.channels,
                partition_limit=partition_limit)
        elif policy == "semantic_gain":
            from .semantic_policy import choose_semantic
            decision, semantic_audit = choose_semantic(
                candidates, executor.scene, available, public.channels,
                semantic_gain_model, partition_limit=partition_limit, ood_mode=ood_mode)
        else:
            decision = _decide(policy, candidates, executor.scene, available,
                               public.channels, gains, question_limit)
        event: dict[str, Any] = {
            "turn": turn,
            "kind": decision.kind,
            "reason": decision.reason,
            "candidate_weights": _candidate_weights(candidates),
            "current_risk": decision.current_risk,
            "expected_risk": decision.expected_risk,
            "remaining_budget_seconds": remaining,
            "available_question_ids": [q.id for q in available],
        }
        if gains is not None:
            event["public_gain_scores"] = gains
        if semantic_audit is not None:
            event["semantic_selection"] = semantic_audit
        if decision.kind == "ask":
            question = decision.question
            if question is None or question.id not in {q.id for q in available}:
                raise ValueError("Policy selected an unavailable question")
            duration = durations[question.id]
            if elapsed + duration > budget + 1e-12 or asked >= max_turns:
                raise ValueError("Question would exceed the declared interaction budget")
            occurrence = occurrences.get(question.id, 0)
            occurrences[question.id] = occurrence + 1
            observed = _sample_observation(case, question, public.channels[question.id], seed, occurrence)
            elapsed += duration
            asked += 1
            event.update({
                "question_id": question.id,
                "question_family": question.family,
                "prompt": question.prompt,
                "observed_response": observed,
                "question_occurrence": occurrence,
                "question_seconds": duration,
                "elapsed_interaction_seconds": elapsed,
            })
            try:
                # The ideal-channel ablation changes planning, not the
                # observations or actual noisy likelihood used in inference.
                candidates = posterior(candidates, question, observed, public.channels[question.id])
                event["posterior_weights"] = _candidate_weights(candidates)
            except ImpossibleObservationError as error:
                event["observation_error"] = str(error)
                event["posterior_weights"] = _candidate_weights(candidates)
                trace.append(event)
                terminal_kind = "defer"
                terminal_reason = "impossible_response_needs_new_evidence"
                break
            trace.append(event)
            continue
        if decision.kind == "execute":
            if decision.plan is None:
                raise ValueError("Execute decision omitted its plan")
            event["plan"] = asdict(decision.plan)
            execution = executor.execute(decision.plan, f"replay:{case.id}:{seed}")
            event["execution"] = asdict(execution)
        trace.append(event)
        terminal_kind = decision.kind
        terminal_reason = decision.reason
        break

    # Evaluation-only boundary: independent annotated intent is unavailable to
    # the public decision function above and is never an inference feature.
    truth = next((candidate.intent for candidate in initial_candidates
                  if candidate.intent.id == case.private.intent_id), None)
    if truth is None:
        raise ValueError("Private target is absent from the declared candidate set")
    task_class = case.private.task_class
    if task_class not in ("actionable", "infeasible", "unsupported"):
        raise ValueError("Unknown private evaluation task_class")
    executed = execution is not None and execution.status != "rejected"
    loss = outcome_loss(before, executor.scene, truth) if executed else None
    success = task_class == "actionable" and execution is not None and execution.status == "succeeded" and loss == 0.0
    wrong = executed and execution.status == "succeeded" and loss != 0.0
    rejected_correctly = task_class in ("infeasible", "unsupported") and not executed and terminal_kind == "defer"
    if success:
        outcome = "success"
    elif wrong:
        outcome = "wrong_execution"
    elif rejected_correctly:
        outcome = "correct_rejection"
    elif terminal_kind == "reobserve":
        outcome = "needs_observation"
    elif execution is not None:
        outcome = "execution_rejected" if execution.status == "rejected" else "execution_failed"
    else:
        outcome = "deferred"
    return {
        "case_id": case.id,
        "policy": policy,
        "seed": seed,
        "budget_seconds": budget,
        "max_turns": max_turns,
        "question_limit": question_limit,
        "gain_shortlist_enabled": gain_model is not None and question_limit is not None and policy in ("consequence", "ideal_channel"),
        "semantic_partition_shortlist_enabled": policy in ("semantic_gain", "semantic_exact"),
        "questions_asked": asked,
        "elapsed_interaction_seconds": elapsed,
        "compute_seconds": perf_counter() - started,
        "physical_motion_seconds": None,
        "success": success,
        "wrong_execution": wrong,
        "correct_rejection": rejected_correctly,
        "executed": executed,
        "outcome": outcome,
        "terminal_reason": terminal_reason,
        "initial_scene_version": before.version,
        "final_scene_version": executor.scene.version,
        "final_locations": dict(executor.scene.locations),
        "trace": trace,
        "provenance": {
            "case": dict(case.metadata),
            "candidate_evidence": public.evidence_source,
            "actual_response_channels": {key: channel.provenance for key, channel in public.channels.items()},
            "interaction_time": "declared_fixture_question_seconds_only",
            "environment": "static_symbolic_replay_no_new_camera_frames",
            "gain_training": gain_model.metadata if gain_model is not None else None,
            "semantic_gain_training": semantic_gain_model.metadata if semantic_gain_model is not None else None,
        },
        "evaluation": {
            "intent_id": truth.id,
            "task_class": task_class,
            "target": asdict(truth),
            "outcome_loss": loss,
            "truth_usage": "environment_answer_sampling_and_final_outcome_scoring_only",
        },
    }


def _summary(episodes: list[dict[str, Any]], policy: str, budget: float) -> dict[str, Any]:
    selected = [episode for episode in episodes if episode["policy"] == policy and episode["budget_seconds"] == budget]
    actionable = [episode for episode in selected if episode["evaluation"]["task_class"] == "actionable"]
    infeasible = [episode for episode in selected if episode["evaluation"]["task_class"] == "infeasible"]
    unsupported = [episode for episode in selected if episode["evaluation"]["task_class"] == "unsupported"]
    successes = sum(episode["success"] for episode in actionable)
    wrong = sum(episode["wrong_execution"] for episode in actionable)
    deferred = sum(not episode["executed"] for episode in actionable)
    failed = len(actionable) - successes - wrong - deferred
    questions = sum(episode["questions_asked"] for episode in selected)
    interaction = sum(episode["elapsed_interaction_seconds"] for episode in selected)
    count = len(selected)
    audits = [event["semantic_selection"] for episode in selected
              for event in episode["trace"] if "semantic_selection" in event]
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    return {
        "policy": policy,
        "budget_seconds": budget,
        "episodes": count,
        "actionable_count": len(actionable),
        "actionable_success_count": successes,
        "actionable_wrong_execution_count": wrong,
        "actionable_defer_count": deferred,
        "actionable_failure_count": failed,
        "actionable_success_rate": ratio(successes, len(actionable)),
        "wrong_execution_rate": ratio(wrong, len(actionable)),
        "defer_rate": ratio(deferred, len(actionable)),
        "infeasible_count": len(infeasible),
        "infeasible_correct_rejection_count": sum(episode["correct_rejection"] for episode in infeasible),
        "unsupported_count": len(unsupported),
        "unsupported_correct_rejection_count": sum(episode["correct_rejection"] for episode in unsupported),
        "needs_observation_count": sum(episode["outcome"] == "needs_observation" for episode in selected),
        "questions_asked": questions,
        "mean_questions": ratio(questions, count),
        "mean_interaction_seconds": ratio(interaction, count),
        "compute_seconds_total": sum(episode["compute_seconds"] for episode in selected),
        "semantic_selection_totals": {
            "decisions": len(audits),
            "channel_evaluated_questions": sum(audit["channel_evaluated_question_count"] for audit in audits),
            "semantic_scored_questions": sum(audit["semantic_scored_question_count"] for audit in audits),
            "fallback_decisions": sum(bool(audit["fallback"]) for audit in audits),
            "expanded_budget_decisions": sum(audit["evaluation_budget_expanded"] for audit in audits),
        },
    }


def evaluate_cases(
    cases: Iterable[Case],
    *,
    repeats: int = 20,
    seed: int = 0,
    budgets: Iterable[float] = (0, 3, 6),
    gain_model: GainModel | None = None,
    question_limit: int | None = None,
    semantic_gain_model: SemanticGainModel | None = None,
    partition_limit: int = 1,
    ood_mode: str = "full_scan",
    policies: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Evaluate four matched engineering controls and retain every episode."""
    data = list(cases)
    if not data:
        raise ValueError("At least one case is required")
    if len({case.id for case in data}) != len(data):
        raise ValueError("Case identifiers must be unique for stable matched sampling")
    _integer(repeats, "repeats", 1)
    _integer(seed, "seed")
    if question_limit is not None:
        _integer(question_limit, "question_limit")
    budget_values = tuple(_finite_nonnegative(budget, "budget") for budget in budgets)
    if not budget_values or len(set(budget_values)) != len(budget_values):
        raise ValueError("At least one unique budget is required")
    episodes = []
    policies = tuple(policies) if policies is not None else ((*POLICIES, "semantic_gain", "semantic_exact") if semantic_gain_model is not None else POLICIES)
    if not policies or len(set(policies)) != len(policies) or any(
        policy not in (*POLICIES, "semantic_gain", "semantic_exact", "bounded") for policy in policies
    ):
        raise ValueError("Policies must be unique supported strategy names")
    for budget in budget_values:
        for policy in policies:
            for case in data:
                for trial in range(repeats):
                    episode_seed = _stable_seed(seed, case.id, trial)
                    episode = run_episode(case, policy=policy, seed=episode_seed,
                                          budget_seconds=budget, gain_model=gain_model,
                                          question_limit=question_limit,
                                          semantic_gain_model=semantic_gain_model,
                                          partition_limit=partition_limit, ood_mode=ood_mode)
                    episode["trial_index"] = trial
                    episodes.append(episode)
    all_synthetic = all(case.metadata.get("synthetic") is True for case in data)
    return {
        "schema_version": 1,
        "evidence_scope": "synthetic_mechanism_replay" if all_synthetic else "source_declared_symbolic_case_replay",
        "all_synthetic": all_synthetic,
        "config": {
            "repeats": repeats,
            "seed": seed,
            "budgets_seconds": list(budget_values),
            "policies": list(policies),
            "max_question_rounds": 3,
            "fixed_trigger_risk": FIXED_TRIGGER_RISK,
            "question_limit": question_limit,
            "semantic_partition_limit": partition_limit if semantic_gain_model is not None else None,
            "semantic_ood_mode": ood_mode if semantic_gain_model is not None else None,
            "sampling": "sha256_seed_case_trial_question_occurrence_policy_and_budget_independent",
            "planning_risk_cost_units": "declared_question_cost_not_seconds",
        },
        "summary": [_summary(episodes, policy, budget) for budget in budget_values for policy in policies],
        "episodes": episodes,
        "provenance": {
            "cases": [{"case_id": case.id, **dict(case.metadata)} for case in data],
            "gain_model": gain_model.to_dict() if gain_model is not None else None,
            "semantic_gain_model": semantic_gain_model.to_dict() if semantic_gain_model is not None else None,
            "physical_robot_connected": False,
            "microphone_or_ASR_invoked": False,
        },
        "caveats": list(CAVEATS) + ([
            "The semantic v2 model ranks ideal answer partitions; all wordings in selected partitions are channel-evaluated.",
            "Ties expand and out-of-range features can trigger explicit full-scan fallback; the partition limit is not a strict question-compute budget.",
            "The support check covers marginal training-feature bounds only; it is not calibrated distribution-shift detection.",
            "The semantic_exact control caches exact ideal MAP loss-reduction by public answer partition; it uses no private target and is only exact within the finite declared symbolic model.",
        ] if semantic_gain_model is not None else []) + ([
            "The bounded strategy was introduced after inspecting v2 fixture failures; reused fixture results are diagnostic regression, not a fresh held-out improvement test.",
            "Bounded pruning relies on a finite exact task-loss model and a response channel conditioned on the ideal semantic answer; equivalence is to the same one-step full scan, not to optimal physical behavior or new theory.",
        ] if "bounded" in policies else []),
    }
