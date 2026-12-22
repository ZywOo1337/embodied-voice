"""Mechanism tests for real probability semantics; no robot transport involved."""

from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodied_voice.channel import ResponseChannel
from embodied_voice.models import Candidate, Effect, Intent, Question, Scene
from embodied_voice.policy import ImpossibleObservationError, choose, expected_question_risk, posterior


def binary(error: float) -> ResponseChannel:
    return ResponseChannel({"left": {"left": 1-error, "right": error},
                            "right": {"left": error, "right": 1-error}})


class ChannelTests(unittest.TestCase):
    def test_rejects_invalid_probability_rows(self):
        for matrix in [{}, {"yes": {}}, {"yes": {"yes": 0.7}},
                       {"yes": {"yes": float("nan")}},
                       {"yes": {"yes": 1.1, "no": -0.1}}]:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                ResponseChannel(matrix)

    def test_fitted_channel_smooths_unobserved_responses(self):
        channel = ResponseChannel.from_counts(
            {"yes": {"yes": 9}, "no": {"no": 3}},
            observation_labels=["yes", "no", "unclear"], alpha=1,
        )
        for row in channel.matrix.values():
            self.assertAlmostEqual(sum(row.values()), 1)
            self.assertTrue(all(value > 0 for value in row.values()))
        self.assertEqual(channel.observations, ("no", "unclear", "yes"))
        self.assertEqual(ResponseChannel.from_dict(channel.to_dict()), channel)
        with self.assertRaises(ValueError):
            ResponseChannel.from_counts({"yes": {"yes": -1}})

    def test_channel_copies_input(self):
        matrix = {"yes": {"yes": 1.0}}
        channel = ResponseChannel(matrix)
        matrix["yes"]["yes"] = 0
        self.assertEqual(channel.likelihood("yes", "yes"), 1)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene("table", 1, {"piece": "source"}, ("left", "right", "source"))
        self.candidates = [
            Candidate(Intent("a", (Effect("piece", "left"),)), 0.5),
            Candidate(Intent("b", (Effect("piece", "right"),)), 0.5),
        ]
        self.question = Question("direction", "左边还是右边？", "direction",
                                 {"a": "left", "b": "right"}, 0.02)

    def test_expected_risk_integrates_noisy_answer(self):
        risk = expected_question_risk(self.candidates, self.scene, self.question, binary(0.05))
        self.assertAlmostEqual(risk, 0.07)
        updated = posterior(self.candidates, self.question, "left", binary(0.05))
        self.assertAlmostEqual(updated[0].weight, 0.95)
        self.assertAlmostEqual(sum(c.weight for c in updated), 1)

    def test_selects_question_by_actual_channel(self):
        naming = Question("region_name", "请说区域名称", "naming", self.question.answers, 0.02)
        decision = choose(self.candidates, self.scene, [self.question, naming],
                          {"direction": binary(0.4), "region_name": binary(0.05)})
        self.assertEqual(decision.kind, "ask")
        self.assertEqual(decision.question.id, "region_name")
        self.assertAlmostEqual(decision.expected_risk, 0.07)

    def test_uninformative_or_too_noisy_question_is_not_rewarded(self):
        for question, channel in [
            (self.question, binary(0.5)),
            (Question("same", "两个都是同一个答案", "same", {"a": "left", "b": "left"}, 0), binary(0.05)),
        ]:
            with self.subTest(question=question.id):
                decision = choose(self.candidates, self.scene, [question], {question.id: channel})
                self.assertEqual(decision.kind, "defer")

    def test_illegal_intent_mass_is_not_removed(self):
        self.scene.locations["other"] = "left"
        self.scene.capacities["left"] = 1
        candidates = [Candidate(self.candidates[0].intent, 0.98),
                      Candidate(self.candidates[1].intent, 0.02)]
        decision = choose(candidates, self.scene, [], {})
        self.assertEqual(decision.kind, "defer")
        self.assertIsNone(decision.plan)

    def test_action_equivalent_intents_execute_without_question(self):
        equivalent = [Candidate(self.candidates[0].intent, 0.5),
                      Candidate(Intent("b", (Effect("piece", "left"),), frame="human"), 0.5)]
        decision = choose(equivalent, self.scene, [self.question], {self.question.id: binary(0.05)})
        self.assertEqual(decision.kind, "execute")
        self.assertAlmostEqual(decision.expected_risk, 0)

    def test_stale_or_unreliable_scene_reobserves(self):
        self.scene.age_seconds = 3
        self.assertEqual(choose(self.candidates, self.scene, [], {}).kind, "reobserve")
        self.scene.age_seconds = 0
        self.scene.reliable = False
        self.assertEqual(choose(self.candidates, self.scene, [], {}).kind, "reobserve")

    def test_unknown_mass_can_prevent_execution(self):
        candidates = [Candidate(self.candidates[0].intent, 0.1),
                      Candidate(Intent("unknown", unknown=True), 0.9)]
        self.assertEqual(choose(candidates, self.scene, [], {}).kind, "defer")

    def test_impossible_response_is_explicit(self):
        with self.assertRaises(ImpossibleObservationError):
            posterior(self.candidates, self.question, "not_in_channel", binary(0.05))

    def test_smoothed_reply_does_not_permanently_delete_candidate(self):
        channel = ResponseChannel.from_counts({"left": {"left": 9}, "right": {"right": 9}})
        updated = posterior(self.candidates, self.question, "left", channel)
        restored = posterior(updated, self.question, "right", channel)
        self.assertTrue(all(candidate.weight > 0 for candidate in updated))
        self.assertAlmostEqual(restored[0].weight, 0.5)

    def test_missing_channel_or_negative_cost_fails(self):
        with self.assertRaises(ValueError):
            choose(self.candidates, self.scene, [self.question], {})
        bad = Question("bad", "bad", "bad", self.question.answers, -0.01)
        with self.assertRaises(ValueError):
            choose(self.candidates, self.scene, [bad], {"bad": binary(0.1)})

    def test_gain_scores_only_change_explicit_question_shortlist(self):
        good = Question("good", "区域名？", "name", self.question.answers, 0.02)
        channels = {"direction": binary(0.45), "good": binary(0.05)}
        scores = {"direction": 99, "good": 0}
        full = choose(self.candidates, self.scene, [self.question, good], channels, gain_scores=scores)
        self.assertEqual(full.question.id, "good")
        limited = choose(self.candidates, self.scene, [self.question, good], channels,
                         gain_scores=scores, question_limit=1)
        self.assertEqual(limited.kind, "defer")
        disabled = choose(self.candidates, self.scene, [good], channels, question_limit=0)
        self.assertEqual(disabled.kind, "defer")

    def test_underflow_does_not_create_impossible_observation(self):
        tiny = ResponseChannel({"left": {"rare": 1e-300, "normal": 1-1e-300},
                                "right": {"rare": 2e-300, "normal": 1-2e-300}})
        updated = posterior(self.candidates, self.question, "rare", tiny)
        self.assertTrue(all(math.isfinite(candidate.weight) for candidate in updated))
        self.assertAlmostEqual(updated[0].weight, 1/3)


if __name__ == "__main__":
    unittest.main()
