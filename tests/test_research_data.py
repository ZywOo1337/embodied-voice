from __future__ import annotations

from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from embodied_voice.gain_v2 import FEATURE_NAMES_V2, LABEL_PROVENANCE_KIND, derive_features, evaluate, load_jsonl, train
from embodied_voice.models import Candidate, Effect, Intent, Question, Scene
from embodied_voice.research_data import (
    PARSER_VERSION, audit_label, fixed_map_plan, generate_dataset,
    generate_frozen_cases, split_dataset, write_dataset,
)
from embodied_voice.scenarios import load_cases


class ResearchDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate_dataset(seed=23, families_per_domain=3)

    def test_all_labels_are_recomputed_from_fixed_parser_and_plan_loss(self):
        for row in self.rows:
            with self.subTest(record=row["id"]):
                audit = audit_label(row)
                self.assertTrue(audit["label_matches"])
                self.assertTrue(audit["features_match"])
                self.assertTrue(audit["original_plan_matches"])
                self.assertTrue(audit["ideal_repaired_plan_matches"])
                self.assertEqual(row["label_provenance"]["kind"], LABEL_PROVENANCE_KIND)
                self.assertEqual(row["label_provenance"]["original_grounder_version"], PARSER_VERSION)
                self.assertEqual(row["label_provenance"]["ideal_repaired_grounder_version"], PARSER_VERSION)
        labels = {row["potential_gain"] for row in self.rows}
        self.assertEqual(labels, {-1.0, 0.0, 1.0})

    def test_features_are_public_only_and_never_include_cost_or_query_duration(self):
        buckets = {}
        for row in self.rows:
            self.assertEqual(set(row["features"]), set(FEATURE_NAMES_V2))
            self.assertNotIn("query_seconds", row["features"])
            self.assertNotIn("repairability", row["features"])
            self.assertTrue(row["metadata"]["synthetic"])
            self.assertFalse(row["metadata"]["asr_recorded"])
            key = (row["group_id"], row["metadata"]["pattern"], row["counterfactual_audit"]["public_question"]["id"])
            if key in buckets:
                self.assertEqual(row["features"], buckets[key])
            buckets[key] = row["features"]

    def test_no_information_and_action_equivalent_repairs_have_zero_gain(self):
        selected = [row for row in self.rows if row["metadata"]["question_family"] == "uninformative_partition"
                    or row["metadata"]["pattern"] == "action_equivalent"]
        self.assertTrue(selected)
        for row in selected:
            self.assertEqual(row["potential_gain"], 0)
            self.assertTrue(all(value == 0 for value in row["features"].values()))

    def test_partial_partition_preserves_unresolved_errors_and_negative_samples(self):
        partial = [row for row in self.rows if row["metadata"]["pattern"] == "partial_partition_nonmonotone"
                   and row["metadata"]["question_family"] == "frame_partition"]
        negative = [row for row in partial if row["potential_gain"] < 0]
        self.assertTrue(negative)
        self.assertEqual(negative[0]["counterfactual_audit"]["original_plan"]["id"], "h0")
        self.assertEqual(negative[0]["counterfactual_audit"]["ideal_repaired_plan"]["id"], "h1")
        self.assertEqual(negative[0]["counterfactual_audit"]["private_target"]["id"], "h2")

    def test_whole_scene_template_families_are_isolated_across_all_splits(self):
        partitions = split_dataset(self.rows)
        self.assertEqual(set(partitions), {"train", "calibration", "test"})
        for field in ("group_id", "scene_family_id", "template_family_id"):
            groups = {split: {row[field] for row in rows} for split, rows in partitions.items()}
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["calibration"] & groups["test"])
            self.assertFalse(groups["train"] & groups["calibration"])
        self.assertEqual(len({row["id"] for row in self.rows}), len(self.rows))
        corrupt = copy.deepcopy(self.rows)
        corrupt[0]["split"] = "test" if corrupt[0]["split"] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "crosses frozen splits"):
            split_dataset(corrupt)

    def test_fixed_parser_uses_map_within_answer_partition_without_target_input(self):
        scene = Scene("test", 1, {"piece": "source"}, ("source", "left", "right"))
        candidates = [Candidate(Intent("a", (Effect("piece", "left"),)), .6),
                      Candidate(Intent("b", (Effect("piece", "right"),)), .4)]
        question = Question("q", "哪边？", "position", {"a": "left", "b": "right"})
        self.assertEqual(fixed_map_plan(candidates, scene).id, "a")
        self.assertEqual(fixed_map_plan(candidates, scene, question=question, ideal_answer="right").id, "b")
        with self.assertRaises(ValueError):
            fixed_map_plan(candidates, scene, question=question, ideal_answer="missing")

    def test_generated_rows_are_compatible_with_v2_training_and_frozen_evaluation(self):
        partitions = split_dataset(self.rows)
        model = train(partitions["train"], seed=23)
        self.assertTrue(model.metadata["all_synthetic"])
        self.assertEqual(model.metadata["training_group_ids"], sorted({row["group_id"] for row in partitions["train"]}))
        self.assertNotEqual(model.metadata["label_range"]["min"], model.metadata["label_range"]["max"])
        report = evaluate(model, partitions["test"])
        self.assertEqual(report["sample_count"], len(partitions["test"]))
        self.assertFalse(report["robot_or_asr_validation"])

    def test_generation_is_reproducible_and_bad_parameters_fail(self):
        self.assertEqual(self.rows, generate_dataset(seed=23, families_per_domain=3))
        self.assertNotEqual(self.rows, generate_dataset(seed=24, families_per_domain=3))
        for kwargs in ({"families_per_domain": 2}, {"families_per_domain": True}, {"seed": False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_dataset(**kwargs)

    def test_write_frozen_manifest_hashes_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_dataset(directory, seed=23, families_per_domain=3)
            self.assertTrue(manifest["all_synthetic"])
            all_rows = load_jsonl(manifest["paths"]["all"])
            self.assertEqual(len(all_rows), len(self.rows))
            self.assertEqual(json.dumps(all_rows, sort_keys=True), json.dumps(self.rows, sort_keys=True))
            self.assertTrue(audit_label(all_rows[0])["original_plan_matches"])
            for name, digest in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256(Path(manifest["paths"][name]).read_bytes()).hexdigest(), digest)
            cases = load_cases(manifest["paths"]["frozen_cases"])
            self.assertEqual(len(cases), manifest["frozen_case_count"])
            self.assertTrue(all(case.metadata["split"] == "test" for case in cases))
            self.assertFalse({case.metadata["group_id"] for case in cases} & set(manifest["split_groups"]["train"]))
            with self.assertRaises(FileExistsError):
                write_dataset(directory, seed=24, families_per_domain=3)

    def test_frozen_cases_keep_private_goal_out_of_public_inputs(self):
        cases = generate_frozen_cases(seed=23, families_per_domain=3)
        self.assertTrue(cases)
        for case in cases:
            public = asdict(case.public)
            self.assertNotIn("private_target", public)
            self.assertNotIn("intent_id", public)
            self.assertEqual(case.metadata["split"], "test")
            self.assertTrue(case.metadata["synthetic"])
            for question in case.public.questions:
                features = derive_features(case.public.candidates, question, case.public.scene)
                self.assertEqual(set(features), set(FEATURE_NAMES_V2))
                self.assertIn(question.id, case.public.channels)


if __name__ == "__main__":
    unittest.main()
