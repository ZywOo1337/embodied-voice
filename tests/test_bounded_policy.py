"""Finite-model equivalence and bound validation, not robot performance tests."""

from dataclasses import replace
import inspect
import random
import unittest

from embodied_voice.bounded_policy import PRUNE_MARGIN, choose_bounded
from embodied_voice.channel import ResponseChannel
from embodied_voice.models import Candidate, Effect, Intent, Question, Scene
from embodied_voice.policy import choose, expected_question_risk
from embodied_voice.scenarios import builtin_cases, symmetric_channel


def binary():
    scene = Scene("public", 1, {"object": "source"}, ("source", "left", "right"))
    candidates = [Candidate(Intent("a", (Effect("object", "left"),)), .5),
                  Candidate(Intent("b", (Effect("object", "right"),)), .5)]
    return candidates, scene


def question(identifier, *, cost=0.0, labels=("left", "right")):
    return Question(identifier, "Choose a goal", "public_partition", dict(zip(("a", "b"), labels)), cost)


class BoundedPolicyTests(unittest.TestCase):
    def assert_reference(self, candidates, scene, questions, channels, **settings):
        reference = choose(candidates, scene, questions, channels, **settings)
        bounded, audit = choose_bounded(candidates, scene, questions, channels, **settings)
        self.assertEqual(bounded, reference)
        self.assertTrue(audit["full_scan_equivalent"])
        self.assertEqual(audit["certified_regret_upper_bound"], 0)
        return bounded, audit

    def test_original_question_order_controls_ties_even_when_bounds_reorder_work(self):
        candidates, scene = binary()
        first = question("first_in_input", cost=.125)
        second = question("second_in_input", cost=0)
        channels = {first.id: symmetric_channel(["left", "right"], 0),
                    second.id: symmetric_channel(["left", "right"], .125)}
        decision, audit = self.assert_reference(candidates, scene, [first, second], channels)
        self.assertEqual(audit["processing_order"], [second.id, first.id])
        self.assertEqual(decision.question.id, first.id)
        self.assertEqual(audit["perfect_channel_evaluated_partition_count"], 1)
        self.assertEqual(audit["actual_question_count"], 2)

    def test_terminal_and_question_tie_keeps_execution(self):
        candidates, scene = binary()
        candidates = [replace(candidates[0], weight=.75), replace(candidates[1], weight=.25)]
        q = question("same_as_terminal", cost=.25)
        decision, audit = self.assert_reference(candidates, scene, [q],
                                               {q.id: symmetric_channel(["left", "right"], 0)})
        self.assertEqual(decision.kind, "execute")
        self.assertEqual(decision.plan.id, "a")
        self.assertEqual(audit["actual_question_count"], 1)

    def test_only_strictly_dominated_bounds_are_pruned(self):
        candidates, scene = binary()
        candidates = [replace(candidates[0], weight=.75), replace(candidates[1], weight=.25)]
        near = question("near_tie", cost=.25 + PRUNE_MARGIN / 2)
        far = question("dominated", cost=.25 + PRUNE_MARGIN * 2)
        channels = {q.id: symmetric_channel(["left", "right"], 0) for q in (near, far)}
        _, audit = self.assert_reference(candidates, scene, [far, near], channels)
        self.assertIn(near.id, audit["evaluated_question_ids"])
        self.assertIn(far.id, audit["pruned_question_ids"])

    def test_perfect_risk_cache_ignores_wording_and_keeps_per_question_cost(self):
        candidates, scene = binary()
        q1 = question("cheap", cost=.01)
        q2 = question("expensive", cost=1, labels=("one", "two"))
        channels = {q1.id: symmetric_channel(["left", "right"], .1),
                    q2.id: symmetric_channel(["one", "two"], .01)}
        decision, audit = self.assert_reference(candidates, scene, [q2, q1], channels)
        self.assertEqual(decision.question.id, "cheap")
        self.assertEqual(audit["available_partition_count"], 1)
        self.assertEqual(audit["perfect_channel_evaluated_partition_count"], 1)
        self.assertEqual(audit["perfect_channel_observation_count"], 2)
        self.assertAlmostEqual(audit["lower_bounds"][q2.id] - audit["lower_bounds"][q1.id], .99)
        self.assertEqual(audit["pruned_question_ids"], [q2.id])
        self.assertEqual(audit["total_response_risk_evaluation_count"], 2)
        self.assertFalse(audit["speedup_claim"])

    def test_partial_partition_bound_cannot_observe_hidden_intent_identity(self):
        candidates, scene = binary()
        q = question("uninformative", cost=.01, labels=("same", "same"))
        channel = ResponseChannel({"same": {"heard": .8, "silence": .2}})
        decision, audit = self.assert_reference(candidates, scene, [q], {q.id: channel})
        self.assertEqual(decision.kind, "defer")
        self.assertAlmostEqual(audit["lower_bounds"][q.id], .36)
        self.assertEqual(audit["actual_question_count"], 0)
        self.assertEqual(audit["perfect_channel_evaluated_partition_count"], 1)

    def test_noisy_answer_actual_risk_is_above_perfect_bound(self):
        candidates, scene = binary()
        q = question("noisy", cost=.02)
        channel = ResponseChannel({"left": {"heard_left": .7, "heard_right": .1, "none": .2},
                                   "right": {"heard_left": .2, "heard_right": .5, "none": .3}})
        _, audit = self.assert_reference(candidates, scene, [q], {q.id: channel})
        actual = expected_question_risk(candidates, scene, q, channel)
        self.assertGreater(actual, audit["lower_bounds"][q.id])
        self.assertLessEqual(actual, audit["upper_bounds"][q.id] + 1e-12)

    def test_unknown_infeasible_and_zero_mass_candidates_remain_in_model(self):
        scene = Scene("blocked", 1, {"object": "source", "block": "left"},
                      ("source", "left", "right"), capacities={"left": 1})
        candidates = [Candidate(Intent("blocked", (Effect("object", "left"),)), .45),
                      Candidate(Intent("possible", (Effect("object", "right"),)), .35),
                      Candidate(Intent("unknown", unknown=True), .2),
                      Candidate(Intent("zero", (Effect("object", "right"),)), 0)]
        q = Question("all", "Which?", "all", {"blocked": "B", "possible": "P", "unknown": "U"}, .03)
        channel = symmetric_channel(["B", "P", "U"], .05)
        _, audit = self.assert_reference(candidates, scene, [q], {q.id: channel})
        # Even a perfect answer leaves abstain loss on blocked and unknown mass.
        self.assertAlmostEqual(audit["lower_bounds"][q.id], (.45 + .2) * .35 + .03)
        self.assertEqual(audit["perfect_channel_observation_count"], 3)

    def test_every_question_channel_is_validated_before_pruning(self):
        candidates, scene = binary()
        q = question("too_expensive", cost=900)
        with self.assertRaisesRegex(ValueError, "No response channel"):
            choose_bounded(candidates, scene, [q], {})
        with self.assertRaisesRegex(ValueError, "missing channel row"):
            choose_bounded(candidates, scene, [q], {q.id: ResponseChannel({"left": {"left": 1}})})
        malformed = symmetric_channel(["left", "right"], .1)
        malformed.matrix["left"]["left"] = 3
        with self.assertRaises(ValueError):
            choose_bounded(candidates, scene, [q], {q.id: malformed})

    def test_scene_guard_precedes_missing_channel_checks(self):
        candidates, scene = binary()
        for guarded in (replace(scene, age_seconds=5), replace(scene, reliable=False)):
            decision, audit = self.assert_reference(candidates, guarded, [question("q")], {})
            self.assertEqual(decision.kind, "reobserve")
            self.assertEqual(audit["selection_mode"], "skipped_for_scene_guard")
            self.assertEqual(audit["total_response_risk_evaluation_count"], 0)

    def test_no_questions_matches_terminal_without_bounds_or_channels(self):
        candidates, scene = binary()
        _, audit = self.assert_reference(candidates, scene, [], {})
        self.assertEqual(audit["available_partition_count"], 0)
        self.assertEqual(audit["total_response_risk_evaluation_count"], 0)

    def test_private_truth_is_absent_from_signature_and_public_decision(self):
        self.assertFalse({"private_target", "truth", "intent_id"} & set(inspect.signature(choose_bounded).parameters))
        cases = [case for case in builtin_cases() if case.id.startswith("sorting_")]
        self.assertNotEqual(cases[0].private, cases[1].private)
        decisions = []
        for case in cases:
            public = case.public
            decision, audit = choose_bounded(public.candidates, public.scene, public.questions, public.channels)
            decisions.append(decision)
            self.assertEqual(audit["certified_regret_upper_bound"], 0)
        self.assertEqual(decisions[0], decisions[1])

    def test_all_authored_mechanism_cases_match_reference(self):
        for case in builtin_cases():
            with self.subTest(case=case.id):
                public = case.public
                self.assert_reference(public.candidates, public.scene, public.questions, public.channels)

    def test_random_finite_models_match_full_scan_and_all_question_bounds(self):
        for seed in range(160):
            rng = random.Random(seed)
            scene = Scene(f"random_{seed}", 1,
                          {"x": "source", "y": "source", "block": "a"},
                          ("source", "a", "b", "c"), capacities={"a": 1, "b": 2, "c": 2})
            candidates = []
            for index in range(rng.randint(2, 6)):
                intent = (Intent(f"h{index}", unknown=True) if rng.random() < .15 else
                          Intent(f"h{index}", (Effect(rng.choice(("x", "y")), rng.choice(("a", "b", "c"))),),
                                 frame=rng.choice(("robot", "human", "world"))))
                candidates.append(Candidate(intent, rng.random() if index == 0 or rng.random() > .1 else 0))
            questions, channels = [], {}
            for index in range(rng.randint(1, 7)):
                labels = [f"z{rng.randrange(rng.randint(1, 4))}" for _ in candidates]
                q = Question(f"q{index}", "Public finite partition", "random_finite",
                             {candidate.intent.id: label for candidate, label in zip(candidates, labels)},
                             rng.choice((0.0, .01, .1, .3, .7)))
                matrix = {}
                for label in set(labels):
                    raw = [rng.random() for _ in range(rng.randint(1, 4))]
                    total = sum(raw)
                    matrix[label] = {f"o{j}": value / total for j, value in enumerate(raw)}
                questions.append(q)
                channels[q.id] = ResponseChannel(matrix, "randomized_finite_test_fixture")
            abstain = rng.choice((.1, .35, .6, 1.0))
            with self.subTest(seed=seed):
                _, audit = self.assert_reference(candidates, scene, questions, channels, abstain_cost=abstain)
                self.assertEqual(set(audit["evaluated_question_ids"]) | set(audit["pruned_question_ids"]),
                                 {q.id for q in questions})
                self.assertFalse(set(audit["evaluated_question_ids"]) & set(audit["pruned_question_ids"]))
                for q in questions:
                    actual = expected_question_risk(candidates, scene, q, channels[q.id], abstain_cost=abstain)
                    self.assertGreaterEqual(actual + PRUNE_MARGIN, audit["lower_bounds"][q.id])
                    self.assertLessEqual(actual, audit["upper_bounds"][q.id] + PRUNE_MARGIN)
                self.assertEqual(audit["total_response_risk_evaluation_count"],
                                 audit["channel_evaluated_question_count"] +
                                 audit["perfect_channel_evaluated_partition_count"])


if __name__ == "__main__":
    unittest.main()
