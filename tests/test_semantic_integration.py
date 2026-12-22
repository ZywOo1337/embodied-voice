"""Integration evidence for v2 experiment wiring, separate from legacy policy."""

import copy
import unittest

from embodied_voice.experiment import POLICIES, evaluate_cases, run_episode
from embodied_voice.gain import GainModel
from embodied_voice.gain_v2 import FEATURE_NAMES_V2, SemanticGainModel
from embodied_voice.scenarios import builtin_cases


def semantic_fixture(*, with_bounds=True):
    metadata = {"fixture_only": True, "all_synthetic": True}
    if with_bounds:
        metadata["training_feature_bounds"] = {
            name: {"min": 0.0, "max": 1.0} for name in FEATURE_NAMES_V2
        }
    return SemanticGainModel((0.0,) * 5 + (1.0,), (0.0,) * 6, (1.0,) * 6, 0.0, metadata)


def stable_episode(episode):
    result = copy.deepcopy(episode)
    result.pop("compute_seconds", None)
    return result


class SemanticExperimentIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.cases = builtin_cases()
        self.sorting = next(case for case in self.cases if case.id == "sorting_preserve_yellow")

    def test_semantic_episode_keeps_two_wordings_and_asks_state(self):
        episode = run_episode(self.sorting, policy="semantic_gain", seed=7,
                              budget_seconds=6, semantic_gain_model=semantic_fixture(),
                              partition_limit=1)
        first = episode["trace"][0]
        self.assertEqual(first["kind"], "ask")
        self.assertEqual(first["question_id"], "state")
        self.assertAlmostEqual(first["expected_risk"], .11)
        audit = first["semantic_selection"]
        self.assertEqual(audit["actual_partition_count"], 1)
        self.assertEqual(audit["actual_question_count"], 2)
        self.assertEqual(audit["channel_evaluated_question_count"], 2)
        self.assertEqual(audit["gain_scores"]["state"], audit["gain_scores"]["negation"])
        self.assertTrue(episode["semantic_partition_shortlist_enabled"])
        self.assertFalse(episode["gain_shortlist_enabled"])

    def test_same_seed_has_stable_public_trace_and_preserves_input_state(self):
        original_locations = dict(self.sorting.public.scene.locations)
        options = dict(policy="semantic_gain", seed=123, budget_seconds=6,
                       semantic_gain_model=semantic_fixture())
        first = run_episode(self.sorting, **options)
        second = run_episode(self.sorting, **options)
        self.assertEqual(stable_episode(first), stable_episode(second))
        self.assertEqual(self.sorting.public.scene.locations, original_locations)

    def test_private_label_does_not_change_the_initial_public_selection(self):
        opposite = next(case for case in self.cases if case.id == "sorting_move_yellow")
        reports = [run_episode(case, policy="semantic_gain", seed=1, budget_seconds=6,
                               semantic_gain_model=semantic_fixture())
                   for case in (self.sorting, opposite)]
        self.assertNotEqual(reports[0]["evaluation"]["intent_id"], reports[1]["evaluation"]["intent_id"])
        for key in ("kind", "reason", "candidate_weights", "current_risk", "expected_risk",
                    "available_question_ids", "question_id", "semantic_selection"):
            self.assertEqual(reports[0]["trace"][0][key], reports[1]["trace"][0][key])

    def test_default_evaluation_keeps_exactly_four_legacy_controls(self):
        report = evaluate_cases([self.sorting], repeats=1, seed=2, budgets=(0, 6))
        self.assertEqual(tuple(report["config"]["policies"]), POLICIES)
        self.assertEqual(len(report["config"]["policies"]), 4)
        self.assertEqual(len(report["episodes"]), 8)
        self.assertTrue(all("semantic_selection" not in event
                            for episode in report["episodes"] for event in episode["trace"]))

    def test_model_adds_fifth_strategy_and_auditable_budget_counts(self):
        report = evaluate_cases([self.sorting], repeats=1, seed=2, budgets=(6,),
                                semantic_gain_model=semantic_fixture())
        self.assertEqual(report["config"]["policies"], list(POLICIES) + ["semantic_gain", "semantic_exact"])
        self.assertEqual(len(report["episodes"]), 6)
        episode = next(item for item in report["episodes"] if item["policy"] == "semantic_gain")
        self.assertEqual(episode["trace"][0]["question_id"], "state")
        summary = next(item for item in report["summary"] if item["policy"] == "semantic_gain")
        self.assertGreaterEqual(summary["semantic_selection_totals"]["channel_evaluated_questions"], 2)
        self.assertEqual(summary["semantic_selection_totals"]["decisions"], len(episode["trace"]))
        self.assertFalse(report["provenance"]["physical_robot_connected"])
        self.assertFalse(report["provenance"]["microphone_or_ASR_invoked"])

    def test_out_of_support_fallback_is_retained_in_episode_evidence(self):
        episode = run_episode(self.sorting, policy="semantic_gain", seed=1,
                              semantic_gain_model=semantic_fixture(with_bounds=False))
        audit = episode["trace"][0]["semantic_selection"]
        self.assertEqual(audit["fallback"], "full_scan_due_to_unsupported_features")
        self.assertEqual(audit["channel_evaluated_question_count"], 2)
        self.assertEqual(set(audit["unsupported_question_ids"]), {"negation", "state"})

    def test_ood_defer_has_zero_channel_evaluations_and_no_execution(self):
        episode = run_episode(self.sorting, policy="semantic_gain", seed=1,
                              semantic_gain_model=semantic_fixture(with_bounds=False), ood_mode="defer")
        self.assertFalse(episode["executed"])
        self.assertEqual(episode["questions_asked"], 0)
        self.assertEqual(episode["trace"][0]["semantic_selection"]["channel_evaluated_question_count"], 0)
        self.assertEqual(episode["terminal_reason"], "semantic_gain_outside_training_support")

    def test_mixed_legacy_and_semantic_models_are_rejected(self):
        legacy = GainModel((0.0,) * 7, (0.0,) * 7, (1.0,) * 7, 0.0, {"fixture_only": True})
        with self.assertRaisesRegex(ValueError, "separately"):
            run_episode(self.sorting, gain_model=legacy, semantic_gain_model=semantic_fixture())
        with self.assertRaisesRegex(ValueError, "separately"):
            evaluate_cases([self.sorting], repeats=1, budgets=(6,),
                           gain_model=legacy, semantic_gain_model=semantic_fixture())
        with self.assertRaises(ValueError):
            run_episode(self.sorting, policy="semantic_gain")


if __name__ == "__main__":
    unittest.main()
