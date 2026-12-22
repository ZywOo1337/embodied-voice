import unittest

from embodied_voice.execution import SymbolicExecutor
from embodied_voice.loss import outcome_loss, plan_loss
from embodied_voice.models import Effect, Intent, Plan, Scene, normalize, Candidate


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene("table", 1, {"blue": "supply", "yellow": "left"}, ("supply", "left", "right"), capacities={"left": 1, "right": 1})
        self.plan = Plan("p", (Effect("blue", "right"),), 1, preserve=("yellow",))

    def test_observed_failure_is_not_announced_as_success(self):
        executor = SymbolicExecutor(self.scene)
        result = executor.execute(self.plan, "drop", fault="drop")
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.verified)
        self.assertEqual(executor.scene.locations["blue"], "supply")

    def test_duplicate_request_does_not_repeat_action(self):
        executor = SymbolicExecutor(self.scene)
        first = executor.execute(self.plan, "same")
        second = executor.execute(self.plan, "same")
        self.assertEqual(first, second)
        self.assertEqual(executor.applied_count, 1)

    def test_idempotency_key_cannot_be_reused_for_different_action(self):
        executor = SymbolicExecutor(self.scene)
        executor.execute(self.plan, "same")
        other = Plan("other", (Effect("yellow", "supply"),), 2)
        self.assertEqual(executor.execute(other, "same").error, "request_id_conflict")

    def test_revision_invalidates_unsubmitted_old_plan(self):
        executor = SymbolicExecutor(self.scene)
        executor.revise(2)
        self.assertEqual(executor.execute(self.plan, "old").error, "stale_command_version")
        self.assertEqual(executor.applied_count, 0)

    def test_occupied_or_stale_plan_cannot_move_objects(self):
        executor = SymbolicExecutor(self.scene)
        occupied = Plan("occupied", (Effect("blue", "left"),), 1)
        self.assertEqual(executor.execute(occupied, "occupied").error, "occupied_target")
        executor.execute(self.plan, "first")
        self.assertEqual(executor.execute(self.plan, "stale").error, "stale_scene_version")

    def test_unrequested_motion_counts_as_task_error(self):
        intent = Intent("goal", (Effect("blue", "right"),))
        extra = Plan("extra", (Effect("blue", "right"), Effect("yellow", "supply")), 1)
        self.assertEqual(plan_loss(extra, intent, self.scene), 1.0)

    def test_candidate_sum_overflow_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize([Candidate(Intent("a"), 1.0e308), Candidate(Intent("b"), 1.0e308)])


if __name__ == "__main__":
    unittest.main()
