import copy
from dataclasses import asdict
import unittest

from embodied_voice.counterfactual import build_records
from embodied_voice.gain import FEATURE_NAMES
from embodied_voice.models import Effect, Intent, Plan
from embodied_voice.scenarios import board_scene


def raw_record():
    scene = board_scene()
    return {
        "schema_version": 1, "id": "fixture", "group_id": "original_recording_group",
        "metadata": {"synthetic": True, "source": "unit_fixture"},
        "grounder_version": "fixed-rule-fixture-0.1",
        "scene": asdict(scene),
        "features": {name: 0.5 for name in FEATURE_NAMES},
        "original_plan": asdict(Plan("original", (Effect("blue_1", "r1c1"),), 1)),
        "ideal_repaired_plan": asdict(Plan("repaired", (Effect("blue_1", "r1c3"),), 1)),
        "private_target": asdict(Intent("goal", (Effect("blue_1", "r1c3"),), ("yellow_1",))),
    }


class CounterfactualTests(unittest.TestCase):
    def test_positive_zero_negative_labels_are_computed_from_losses(self):
        positive = raw_record()
        zero = copy.deepcopy(positive)
        zero["id"] = "zero"
        zero["original_plan"] = copy.deepcopy(zero["ideal_repaired_plan"])
        negative = copy.deepcopy(positive)
        negative["id"] = "negative"
        negative["original_plan"], negative["ideal_repaired_plan"] = negative["ideal_repaired_plan"], negative["original_plan"]
        self.assertEqual([r["potential_gain"] for r in build_records([positive, zero, negative])], [1.0, 0.0, -1.0])

    def test_unknown_nonexistent_or_infeasible_targets_are_rejected(self):
        for mode in ("unknown", "ghost", "occupied"):
            raw = raw_record()
            if mode == "unknown":
                raw["private_target"]["unknown"] = True
            elif mode == "ghost":
                raw["private_target"]["effects"][0]["subject"] = "ghost"
            else:
                raw["private_target"]["effects"][0]["value"] = "r2c2"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                build_records([raw])

    def test_private_annotations_cannot_become_inference_features(self):
        raw = raw_record()
        raw["features"]["private_target"] = raw["private_target"]
        with self.assertRaises(ValueError):
            build_records([raw])

    def test_versions_must_not_create_a_spurious_gain(self):
        for field in ("scene_version", "command_version"):
            raw = raw_record()
            raw["ideal_repaired_plan"][field] = 2
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_records([raw])

    def test_provenance_survives_without_private_goal_in_output(self):
        raw = raw_record()
        raw["speaker_id"] = "anonymous_dev_1"
        output = build_records([raw])[0]
        self.assertEqual(output["speaker_id"], "anonymous_dev_1")
        self.assertTrue(output["metadata"]["synthetic"])
        self.assertNotIn("private_target", output)
        self.assertNotIn("ideal_repaired_plan", output)
        self.assertEqual(output["label_provenance"]["original_loss"], 1.0)


if __name__ == "__main__":
    unittest.main()
