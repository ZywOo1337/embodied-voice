"""Regression cases from independent contract and symbolic-execution review."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodied_voice.execution import SymbolicExecutor
from embodied_voice.loss import outcome_loss
from embodied_voice.models import Effect, Intent, Plan, Scene


class ContractRegressionTests(unittest.TestCase):
    def test_nonfinite_or_negative_observation_age_cannot_execute(self):
        for age in (float("nan"), float("inf"), -1.0):
            with self.subTest(age=age):
                # Either validating the scene on construction or rejecting it
                # at the executor boundary is acceptable; executing is not.
                try:
                    scene = Scene("s", 1, {"piece": "source"}, ("source", "target"),
                                  age_seconds=age)
                    executor = SymbolicExecutor(scene)
                except ValueError:
                    continue
                result = executor.execute(Plan("p", (Effect("piece", "target"),), 1), "request")
                self.assertEqual(result.status, "rejected")
                self.assertEqual(executor.applied_count, 0)

    def test_revision_requires_finite_positive_integer(self):
        for version in (1.5, float("nan"), float("inf"), "2", True):
            with self.subTest(version=version):
                executor = SymbolicExecutor(Scene("s", 1, {"piece": "source"}, ("source", "target")))
                with self.assertRaises(ValueError):
                    executor.revise(version)
                self.assertEqual(executor.command_version, 1)

    def test_boolean_scene_version_cannot_alias_integer_one(self):
        try:
            scene = Scene("s", True, {"piece": "source"}, ("source", "target"))
            executor = SymbolicExecutor(scene)
        except ValueError:
            return
        result = executor.execute(Plan("p", (Effect("piece", "target"),), 1), "request")
        self.assertEqual(result.status, "rejected")
        self.assertEqual(executor.applied_count, 0)

    def test_string_reliability_cannot_be_treated_as_true(self):
        try:
            scene = Scene("s", 1, {"piece": "source"}, ("source", "target"),
                          reliable="false")
            executor = SymbolicExecutor(scene)
        except ValueError:
            return
        result = executor.execute(Plan("p", (Effect("piece", "target"),), 1), "request")
        self.assertEqual(result.status, "rejected")
        self.assertEqual(executor.applied_count, 0)

    def test_nonexistent_target_object_cannot_receive_success(self):
        before = Scene("s", 1, {"piece": "source"}, ("source", "target"))
        after = before.copy()
        after.locations["ghost"] = "target"
        impossible_target = Intent("ghost", (Effect("ghost", "target"),))
        self.assertEqual(outcome_loss(before, after, impossible_target), 1.0)


if __name__ == "__main__":
    unittest.main()
