"""Behavioral tests for honest semantic-partition candidate budgeting."""

from dataclasses import replace
import unittest

from embodied_voice.gain_v2 import FEATURE_NAMES_V2, SemanticGainModel
from embodied_voice.models import Candidate, Effect, Intent, Question, Scene
from embodied_voice.policy import choose
from embodied_voice.scenarios import builtin_cases, symmetric_channel
from embodied_voice.semantic_policy import (
    canonical_partition, choose_semantic, select_semantic_questions,
)


def model(*, entropy_weight=1.0, bounds=True):
    weights = tuple(entropy_weight if name == "semantic_entropy" else 0.0 for name in FEATURE_NAMES_V2)
    metadata = {"fixture_only": True}
    if bounds:
        metadata["training_feature_bounds"] = {name: {"min": 0.0, "max": 1.0} for name in FEATURE_NAMES_V2}
    return SemanticGainModel(weights, (0.0,) * 6, (1.0,) * 6, 0.0, metadata)


def four_way():
    scene = Scene("public", 1, {"object": "source"}, ("source", "a", "b", "c", "d"))
    candidates = [Candidate(Intent(key, (Effect("object", key),)), .25) for key in "abcd"]
    questions = [
        Question("fine", "Which destination?", "fine", dict(zip("abcd", "1234"))),
        Question("binary", "Which side?", "binary", dict(zip("abcd", "LLRR"))),
        Question("none", "Ready?", "none", dict.fromkeys("abcd", "yes")),
    ]
    channels = {question.id: symmetric_channel(sorted(set(question.answers.values())), .01)
                for question in questions}
    return candidates, scene, questions, channels


class PartitionSelectionTests(unittest.TestCase):
    def test_answer_label_renaming_and_input_order_do_not_change_partition(self):
        candidates, scene, questions, _ = four_way()
        binary = questions[1]
        renamed = replace(binary, id="reworded", answers=dict(zip("abcd", "XXYY")))
        self.assertEqual(canonical_partition(candidates, binary),
                         canonical_partition(list(reversed(candidates)), renamed))
        selected, audit = select_semantic_questions(candidates, scene, [binary, renamed], model())
        self.assertEqual({question.id for question in selected}, {"binary", "reworded"})
        self.assertEqual(audit["available_partition_count"], 1)
        self.assertEqual(audit["actual_question_count"], 2)
        self.assertEqual(audit["gain_scores"]["binary"], audit["gain_scores"]["reworded"])

    def test_limit_ranks_partitions_and_preserves_all_wordings(self):
        candidates, scene, questions, _ = four_way()
        alternative = replace(questions[0], id="fine_other_words", cost=50,
                              answers=dict(zip("abcd", "ABCD")))
        selected, audit = select_semantic_questions(candidates, scene, questions + [alternative], model())
        self.assertEqual({question.id for question in selected}, {"fine", "fine_other_words"})
        self.assertEqual(audit["requested_partition_count"], 1)
        self.assertEqual(audit["actual_partition_count"], 1)
        self.assertEqual(audit["requested_question_count"], 2)
        self.assertEqual(audit["actual_question_count"], 2)
        self.assertEqual(audit["semantic_scored_question_count"], 4)
        self.assertEqual(audit["channel_evaluated_question_count"], 0)

    def test_cutoff_ties_expand_and_report_actual_work(self):
        candidates, scene, questions, _ = four_way()
        selected, audit = select_semantic_questions(candidates, scene, questions, model(entropy_weight=0))
        self.assertEqual(len(selected), 3)
        self.assertEqual(audit["requested_partition_count"], 1)
        self.assertEqual(audit["actual_partition_count"], 3)
        self.assertEqual(audit["tie_extension_partition_count"], 2)
        self.assertTrue(audit["evaluation_budget_expanded"])
        self.assertIsNone(audit["fallback"])

    def test_nearly_equal_cutoff_scores_are_retained_within_tolerance(self):
        candidates, scene, questions, _ = four_way()
        selected, audit = select_semantic_questions(candidates, scene, questions,
                                                    model(entropy_weight=5e-13))
        self.assertEqual(len(selected), 3)
        selected, _ = select_semantic_questions(candidates, scene, questions,
                                                model(entropy_weight=1e-8))
        self.assertEqual([question.id for question in selected], ["fine"])

    def test_unsupported_question_triggers_explicit_full_scan(self):
        candidates, scene, questions, _ = four_way()
        narrow = model()
        narrow.metadata["training_feature_bounds"]["semantic_entropy"]["max"] = .8
        selected, audit = select_semantic_questions(candidates, scene, questions, narrow)
        self.assertEqual(len(selected), 3)
        self.assertEqual(audit["fallback"], "full_scan_due_to_unsupported_features")
        self.assertEqual(audit["actual_partition_count"], 3)
        self.assertEqual(audit["unsupported_question_ids"], ["fine"])
        self.assertFalse(audit["support"]["fine"]["supported"])
        self.assertTrue(audit["evaluation_budget_expanded"])

    def test_missing_bounds_defer_and_explicit_full_scan(self):
        candidates, scene, questions, _ = four_way()
        selected, audit = select_semantic_questions(candidates, scene, questions, model(bounds=False),
                                                    ood_mode="defer")
        self.assertEqual(selected, [])
        self.assertTrue(audit["requires_defer"])
        self.assertEqual(audit["actual_question_count"], 0)
        self.assertEqual(audit["support"]["fine"]["reason"], "missing_training_bounds")
        selected, audit = select_semantic_questions(candidates, scene, questions, model(bounds=False),
                                                    partition_limit=None, ood_mode="defer")
        self.assertEqual(len(selected), 3)
        self.assertFalse(audit["requires_defer"])
        self.assertEqual(audit["selection_mode"], "explicit_full_scan")

    def test_explicit_zero_disables_clarification_even_outside_support(self):
        candidates, scene, questions, _ = four_way()
        selected, audit = select_semantic_questions(candidates, scene, questions, model(bounds=False),
                                                    partition_limit=0)
        self.assertEqual(selected, [])
        self.assertEqual(audit["selection_mode"], "clarification_disabled")
        self.assertIsNone(audit["fallback"])

    def test_invalid_options_duplicate_ids_and_missing_answers_rejected(self):
        candidates, scene, questions, _ = four_way()
        for limit in (-1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                select_semantic_questions(candidates, scene, questions, model(), partition_limit=limit)
        with self.assertRaises(ValueError):
            select_semantic_questions(candidates, scene, questions, model(), ood_mode="pretend_supported")
        with self.assertRaises(ValueError):
            select_semantic_questions(candidates, scene, [questions[0], questions[0]], model())
        with self.assertRaises(ValueError):
            select_semantic_questions(candidates, scene, [replace(questions[0], answers={})], model())


class SemanticChoiceTests(unittest.TestCase):
    def test_sorting_keeps_state_wording_and_uses_its_actual_channel(self):
        public = next(case.public for case in builtin_cases() if case.id == "sorting_preserve_yellow")
        decision, audit = choose_semantic(public.candidates, public.scene, public.questions,
                                         public.channels, model(), partition_limit=1)
        self.assertEqual(decision.kind, "ask")
        self.assertEqual(decision.question.id, "state")
        self.assertAlmostEqual(decision.expected_risk, .11)
        self.assertEqual(audit["actual_partition_count"], 1)
        self.assertEqual(audit["actual_question_count"], 2)
        self.assertEqual(audit["channel_evaluated_question_count"], 2)
        self.assertEqual(audit["gain_scores"]["negation"], audit["gain_scores"]["state"])

    def test_ood_full_scan_matches_ordinary_full_expected_risk(self):
        public = next(case.public for case in builtin_cases() if case.id == "sorting_preserve_yellow")
        ordinary = choose(public.candidates, public.scene, public.questions, public.channels)
        decision, audit = choose_semantic(public.candidates, public.scene, public.questions,
                                         public.channels, model(bounds=False))
        self.assertEqual(decision, ordinary)
        self.assertEqual(audit["fallback"], "full_scan_due_to_unsupported_features")
        self.assertEqual(audit["channel_evaluated_question_count"], 2)

    def test_ood_defer_reports_abstain_cost_and_does_not_integrate_channels(self):
        public = next(case.public for case in builtin_cases() if case.id == "sorting_preserve_yellow")
        decision, audit = choose_semantic(public.candidates, public.scene, public.questions,
                                         {}, model(bounds=False), ood_mode="defer")
        self.assertEqual(decision.kind, "defer")
        self.assertEqual(decision.reason, "semantic_gain_outside_training_support")
        self.assertEqual(decision.expected_risk, .35)
        self.assertIsNone(decision.plan)
        self.assertEqual(audit["channel_evaluated_question_count"], 0)

    def test_scene_guards_precede_semantic_model_and_channel_evaluation(self):
        candidates, scene, questions, _ = four_way()
        for guarded in (replace(scene, age_seconds=10), replace(scene, reliable=False)):
            decision, audit = choose_semantic(candidates, guarded, questions, {}, model(bounds=False),
                                             ood_mode="defer")
            self.assertEqual(decision.kind, "reobserve")
            self.assertEqual(audit["selection_mode"], "skipped_for_scene_guard")
            self.assertEqual(audit["semantic_scored_question_count"], 0)
            self.assertEqual(audit["channel_evaluated_question_count"], 0)

    def test_private_truth_changes_cannot_change_the_public_choice(self):
        cases = [case for case in builtin_cases() if case.id.startswith("sorting_")]
        first, second = cases
        self.assertNotEqual(first.private.intent_id, second.private.intent_id)
        results = [choose_semantic(case.public.candidates, case.public.scene,
                                  case.public.questions, case.public.channels, model()) for case in cases]
        self.assertEqual(results[0], results[1])

    def test_missing_channel_for_retained_wording_is_an_error(self):
        public = next(case.public for case in builtin_cases() if case.id == "sorting_preserve_yellow")
        with self.assertRaises(ValueError):
            choose_semantic(public.candidates, public.scene, public.questions,
                            {"negation": public.channels["negation"]}, model())

    def test_no_questions_returns_ordinary_baseline(self):
        public = next(case.public for case in builtin_cases() if case.id == "board_clear")
        decision, audit = choose_semantic(public.candidates, public.scene, [], {}, model(bounds=False))
        self.assertEqual(decision.kind, "execute")
        self.assertEqual(audit["actual_partition_count"], 0)
        self.assertEqual(audit["channel_evaluated_question_count"], 0)


if __name__ == "__main__":
    unittest.main()
