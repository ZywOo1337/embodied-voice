"""Mechanism replay checks, not empirical research-performance assertions."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodied_voice.channel import ResponseChannel
from embodied_voice.experiment import evaluate_cases, run_episode
from embodied_voice.gain import FEATURE_NAMES
from embodied_voice.models import Candidate, Effect, Intent, Question
from embodied_voice.scenarios import Case, PrivateTruth, PublicInput, board_scene, builtin_cases, symmetric_channel


def _without_compute(episode):
    result = dict(episode)
    result.pop("compute_seconds")
    return result


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.cases = {case.id: case for case in builtin_cases()}

    def test_reproducible_answers_and_budget_accounting(self):
        case = self.cases["board_noisy_answer_right"]
        first = run_episode(case, seed=3, budget_seconds=6)
        second = run_episode(case, seed=3, budget_seconds=6)
        self.assertEqual(_without_compute(first), _without_compute(second))
        self.assertLessEqual(first["elapsed_interaction_seconds"], 6)
        self.assertEqual(first["elapsed_interaction_seconds"], sum(event.get("question_seconds", 0) for event in first["trace"]))
        self.assertLessEqual(first["questions_asked"], 3)
        self.assertEqual(first["trace"][0]["question_id"], "number")
        self.assertIsNone(first["physical_motion_seconds"])

    def test_no_questions_can_exceed_budget_or_round_limit(self):
        case = self.cases["board_noisy_answer_left"]
        for policy in ("fixed", "consequence", "ideal_channel", "top1"):
            for budget in (0, 2.49, 2.5, 2.99, 3, 5, 6):
                result = run_episode(case, policy=policy, seed=11, budget_seconds=budget, max_turns=1)
                self.assertLessEqual(result["elapsed_interaction_seconds"], budget + 1e-12)
                self.assertLessEqual(result["questions_asked"], 1)
                if budget < 2.5:
                    self.assertEqual(result["questions_asked"], 0)

    def test_initial_stale_scene_exits_without_fabricated_observation(self):
        case = self.cases["board_stale"]
        before = dict(case.public.scene.locations)
        for policy in ("fixed", "consequence", "ideal_channel", "top1"):
            result = run_episode(case, policy=policy)
            self.assertEqual(result["outcome"], "needs_observation")
            self.assertFalse(result["executed"])
            self.assertEqual(result["questions_asked"], 0)
            self.assertEqual(result["initial_scene_version"], result["final_scene_version"])
            self.assertEqual(result["final_locations"], before)
        self.assertEqual(case.public.scene.age_seconds, 5.0)

    def test_private_label_does_not_change_first_decision(self):
        source = self.cases["board_noisy_answer_left"]
        left = Case("same_public", source.public, PrivateTruth("left"), source.metadata)
        right = Case("same_public", source.public, PrivateTruth("right"), source.metadata)
        first = run_episode(left, seed=9)["trace"][0]
        second = run_episode(right, seed=9)["trace"][0]
        for key in ("kind", "reason", "candidate_weights", "expected_risk", "question_id"):
            self.assertEqual(first[key], second[key])
        self.assertNotIn("intent_id", first)
        self.assertNotIn("true_response", first)

    def test_greedy_does_not_substitute_a_feasible_target(self):
        result = run_episode(self.cases["board_occupied"], policy="top1")
        self.assertEqual(result["outcome"], "correct_rejection")
        self.assertFalse(result["executed"])
        self.assertEqual(result["final_locations"]["blue_1"], "supply")

    def test_wrong_greedy_execution_is_scored_against_private_outcome(self):
        case = self.cases["board_noisy_answer_right"]
        result = run_episode(case, policy="top1")
        self.assertTrue(result["executed"])
        self.assertTrue(result["wrong_execution"])
        self.assertFalse(result["success"])
        self.assertEqual(result["evaluation"]["outcome_loss"], 1.0)
        self.assertEqual(result["final_locations"]["blue_1"], "r1c1")

    def test_ideal_changes_planning_only_not_actual_posterior(self):
        case = self.cases["board_noisy_answer_left"]
        ideal = run_episode(case, policy="ideal_channel", seed=9, budget_seconds=3)
        fixed = run_episode(case, policy="fixed", seed=9, budget_seconds=3)
        ideal_ask = next(event for event in ideal["trace"] if event["kind"] == "ask")
        fixed_ask = next(event for event in fixed["trace"] if event["kind"] == "ask")
        self.assertEqual(ideal_ask["question_id"], "direction")
        self.assertEqual(ideal_ask["observed_response"], fixed_ask["observed_response"])
        self.assertEqual(ideal_ask["posterior_weights"], fixed_ask["posterior_weights"])
        self.assertTrue(all(0 < weight < 1 for weight in ideal_ask["posterior_weights"].values()))

    def test_gain_shortlist_uses_public_features_only(self):
        seen = []

        class PublicOnlyModel:
            metadata = {"all_synthetic": True, "source": "test_only"}

            def score(self, features):
                seen.append(dict(features))
                if set(features) != set(FEATURE_NAMES):
                    raise AssertionError("Unexpected annotation feature")
                return 100.0 if features["repairability"] > 0.9 else 0.0

        result = run_episode(self.cases["board_noisy_answer_right"], seed=4,
                             gain_model=PublicOnlyModel(), question_limit=1)
        self.assertTrue(result["gain_shortlist_enabled"])
        self.assertTrue(seen)
        self.assertEqual(result["trace"][0]["question_id"], "number")
        self.assertTrue(all("potential_gain" not in features and "intent_id" not in features for features in seen))

    def test_action_equivalent_phrases_do_not_require_a_question(self):
        result = run_episode(self.cases["board_equivalent"])
        self.assertTrue(result["success"])
        self.assertEqual(result["questions_asked"], 0)

    def test_summary_separates_success_from_correct_rejection(self):
        report = evaluate_cases([self.cases["board_clear"], self.cases["board_occupied"], self.cases["unsupported"]], repeats=2, budgets=(0, 3))
        self.assertEqual(len(report["episodes"]), 3 * 2 * 2 * 4)
        self.assertEqual(len(report["summary"]), 8)
        for summary in report["summary"]:
            self.assertEqual(summary["actionable_count"], 2)
            self.assertEqual(summary["actionable_success_count"], 2)
            self.assertEqual(summary["infeasible_correct_rejection_count"], 2)
            self.assertEqual(summary["unsupported_correct_rejection_count"], 2)
            self.assertEqual(summary["actionable_success_rate"], 1.0)
        self.assertTrue(report["all_synthetic"])
        self.assertFalse(report["provenance"]["physical_robot_connected"])
        self.assertFalse(report["provenance"]["microphone_or_ASR_invoked"])
        self.assertTrue(report["caveats"])
        json.dumps(report, ensure_ascii=False, allow_nan=False)

    def test_invalid_configuration_is_rejected(self):
        case = self.cases["board_clear"]
        for budget in (-1, float("nan"), True):
            with self.assertRaises(ValueError):
                run_episode(case, budget_seconds=budget)
        with self.assertRaises(ValueError):
            run_episode(case, max_turns=-1)
        with self.assertRaises(ValueError):
            run_episode(case, policy="paper_SOTA")
        with self.assertRaises(ValueError):
            evaluate_cases([case, case])
        with self.assertRaises(ValueError):
            evaluate_cases([case], repeats=0)
        with self.assertRaises(ValueError):
            evaluate_cases([case], budgets=(0, 0))


if __name__ == "__main__":
    unittest.main()
