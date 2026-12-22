from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import patch

from embodied_voice.channel import ResponseChannel
from embodied_voice.exact_potential import choose_exact_semantic, exact_question_potential
from embodied_voice.models import Candidate, Effect, Intent, Question, Scene
from embodied_voice.research_data import generate_dataset
from embodied_voice.scenarios import symmetric_channel


class ExactPotentialTests(unittest.TestCase):
    def fixture(self):
        scene = Scene("public", 1, {"piece": "source"}, ("source", "left", "right"))
        candidates = [Candidate(Intent("a", (Effect("piece", "left"),)), .6),
                      Candidate(Intent("b", (Effect("piece", "right"),)), .4)]
        question = Question("q", "左边还是右边？", "direction", {"a": "left", "b": "right"}, .05)
        return candidates, scene, question

    def test_exact_expected_loss_improvement_and_no_information(self):
        candidates, scene, question = self.fixture()
        self.assertAlmostEqual(exact_question_potential(candidates, scene, question), .4)
        self.assertEqual(exact_question_potential(candidates, scene, replace(question, answers={"a": "same", "b": "same"})), 0)
        self.assertAlmostEqual(exact_question_potential(candidates, scene, replace(question, cost=999)), .4)

    def test_action_equivalent_hypotheses_have_zero_potential(self):
        candidates, scene, question = self.fixture()
        candidates[1] = replace(candidates[1], intent=replace(candidates[0].intent, id="b", frame="user"))
        self.assertEqual(exact_question_potential(candidates, scene, question), 0)

    def test_partial_partition_can_have_negative_individual_improvements(self):
        _, scene, _ = self.fixture()
        candidates = [Candidate(Intent("h0", (Effect("piece", "left"),), frame="robot"), .5),
                      Candidate(Intent("h1", (Effect("piece", "right"),), frame="user"), .3),
                      Candidate(Intent("h2", (Effect("piece", "left"),), frame="user"), .2)]
        question = Question("frame", "谁的视角？", "frame", {"h0": "robot", "h1": "user", "h2": "user"})
        self.assertAlmostEqual(exact_question_potential(candidates, scene, question), .1)

    def test_all_wordings_in_retained_partition_use_their_actual_channels(self):
        candidates, scene, direction = self.fixture()
        number = replace(direction, id="numbers", prompt="一号还是二号？", family="numbers",
                         answers={"a": "one", "b": "two"})
        channels = {direction.id: symmetric_channel(["left", "right"], .4),
                    number.id: symmetric_channel(["one", "two"], .05)}
        with patch("embodied_voice.exact_potential.exact_question_potential", wraps=exact_question_potential) as compute:
            decision, audit = choose_exact_semantic(candidates, scene, [direction, number], channels, partition_limit=1)
        self.assertEqual(compute.call_count, 1)
        self.assertEqual(decision.question.id, "numbers")
        self.assertEqual(audit["available_partition_count"], 1)
        self.assertEqual(audit["actual_question_count"], 2)
        self.assertEqual(audit["channel_evaluated_question_count"], 2)
        self.assertEqual(audit["semantic_scored_question_count"], 1)
        self.assertEqual(audit["semantic_assigned_question_count"], 2)
        self.assertFalse(audit["private_target_accessed"])
        self.assertIsNone(audit["fallback"])

    def test_partition_score_ties_expand_budget_explicitly(self):
        scene = Scene("public", 1, {"piece": "source"}, ("source", "d0", "d1", "d2", "d3"))
        candidates = [Candidate(Intent(f"h{i}", (Effect("piece", f"d{i}"),)), .25) for i in range(4)]
        questions = [Question("q0", "前两个还是后两个？", "a", {f"h{i}": "a" if i < 2 else "b" for i in range(4)}),
                     Question("q1", "奇数还是偶数？", "b", {f"h{i}": "a" if i % 2 else "b" for i in range(4)})]
        channels = {question.id: symmetric_channel(["a", "b"], .05) for question in questions}
        _, audit = choose_exact_semantic(candidates, scene, questions, channels, partition_limit=1)
        self.assertTrue(audit["evaluation_budget_expanded"])
        self.assertEqual(audit["actual_partition_count"], 2)
        self.assertEqual(audit["tie_extension_partition_count"], 1)

    def test_scene_guards_and_zero_limit_do_not_read_channels(self):
        class UnreadableChannels(dict):
            def __getitem__(self, key):
                raise AssertionError("Read channel unexpectedly")
        candidates, scene, question = self.fixture()
        stale = replace(scene, age_seconds=5)
        decision, audit = choose_exact_semantic(candidates, stale, [question], UnreadableChannels())
        self.assertEqual(decision.kind, "reobserve")
        self.assertEqual(audit["semantic_scored_question_count"], 0)
        decision, audit = choose_exact_semantic(candidates, scene, [question], UnreadableChannels(), partition_limit=0)
        self.assertEqual(audit["channel_evaluated_question_count"], 0)
        self.assertEqual(audit["semantic_scored_question_count"], 0)

    def test_input_validation_and_full_scan(self):
        candidates, scene, question = self.fixture()
        channels = {question.id: symmetric_channel(["left", "right"], .1)}
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                choose_exact_semantic(candidates, scene, [question], channels, partition_limit=value)
        _, audit = choose_exact_semantic(candidates, scene, [question], channels, partition_limit=None)
        self.assertEqual(audit["selection_mode"], "explicit_full_scan")
        self.assertEqual(audit["actual_question_count"], 1)


if __name__ == "__main__":
    unittest.main()
