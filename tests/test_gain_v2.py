"""Contracts that distinguish semantic potential from cost/channel utility."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest

from embodied_voice.gain import GainModel
from embodied_voice.gain_v2 import (
    FEATURE_NAMES_V2, LABEL_PROVENANCE_KIND, SemanticGainModel, derive_features,
    evaluate, feature_vector, load_jsonl, split_by_group, train,
)
from embodied_voice.models import Candidate, Effect, Intent, Question, Scene


def fixture():
    scene = Scene("public", 1, {"red": "supply", "blue": "supply"},
                  ("supply", "left", "right"))
    candidates = [
        Candidate(Intent("left", (Effect("red", "left"),), preserve=("blue",)), .6),
        Candidate(Intent("right", (Effect("red", "right"),), preserve=("blue",)), .4),
    ]
    question = Question("direction", "放左边还是右边？", "destination",
                        {"left": "左边", "right": "右边"}, .05)
    return candidates, question, scene


def row(value, gain, group="family-a", **extra):
    features = dict.fromkeys(FEATURE_NAMES_V2, 0.0)
    features["effect_disagreement"] = value
    features["semantic_entropy"] = value
    result = {
        "features": features, "potential_gain": gain, "group_id": group,
        "metadata": {"source": "unit_symbolic_loss_fixture", "synthetic": True},
        "label_provenance": {
            "kind": LABEL_PROVENANCE_KIND,
            "original_loss": max(0, gain), "ideal_repaired_loss": max(0, -gain),
        },
    }
    result.update(extra)
    return result


class PublicSemanticFeatureTests(unittest.TestCase):
    def test_same_partition_ignores_wording_time_cost_and_channel(self):
        candidates, question, scene = fixture()
        baseline = derive_features(candidates, question, scene)
        changed = replace(question, id="numbers", prompt="一号还是二号？", family="other",
                          answers={"left": "一号", "right": "二号"}, cost=900)
        self.assertEqual(baseline, derive_features(candidates, changed, scene))
        self.assertEqual(baseline, derive_features(candidates, question,
                         replace(scene, age_seconds=999, reliable=False)))
        model = train([row(.1, 0), row(.9, .8, "family-b")])
        self.assertEqual(model.score(baseline), model.score(derive_features(candidates, changed, scene)))
        # Duration/repairability live outside the extractor; injecting either as
        # a putative feature must fail rather than silently influence a score.
        for key in ("query_seconds", "repairability", "response_error", "private_target"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                model.score(dict(baseline, **{key: .8}))

    def test_private_annotation_change_does_not_change_public_features(self):
        candidates, question, scene = fixture()
        records = [{"private_target": "left", "actual_answer": "左边"},
                   {"private_target": "right", "actual_answer": "右边"}]
        outputs = []
        for record in records:
            record["features"] = derive_features(candidates, question, scene)
            outputs.append(record["features"])
        self.assertEqual(outputs[0], outputs[1])
        with self.assertRaises(ValueError):
            feature_vector(records[0])

    def test_no_information_and_equivalent_consequences_have_zero_features(self):
        candidates, question, scene = fixture()
        useless = replace(question, answers={"left": "确认", "right": "确认"})
        self.assertTrue(all(value == 0 for value in derive_features(candidates, useless, scene).values()))
        equivalent = [candidates[0], Candidate(replace(candidates[0].intent, id="same", frame="robot"), .4)]
        differentiating = replace(question, answers={"left": "世界", "same": "机器人"})
        self.assertTrue(all(value == 0 for value in derive_features(equivalent, differentiating, scene).values()))

    def test_public_object_destination_preserve_and_frame_axes(self):
        candidates, question, scene = fixture()
        values = derive_features(candidates, question, scene)
        self.assertGreater(values["destination_ambiguity"], 0)
        self.assertEqual(values["object_ambiguity"], 0)
        object_candidates = [candidates[0], Candidate(Intent("right", (Effect("blue", "left"),),
                                             preserve=("red",), frame="robot"), .4)]
        values = derive_features(object_candidates, question, scene)
        for key in ("object_ambiguity", "negation_uncertainty", "frame_uncertainty"):
            self.assertGreater(values[key], 0)
        self.assertTrue(all(0 <= value <= 1 for value in values.values()))

    def test_missing_answer_rejected_but_infeasible_mass_not_discarded(self):
        candidates, question, scene = fixture()
        with self.assertRaises(ValueError):
            derive_features(candidates, replace(question, answers={"left": "left"}), scene)
        blocked = replace(scene, locations={"red": "supply", "blue": "left"},
                          capacities={"left": 1})
        self.assertGreater(derive_features(candidates, question, blocked)["destination_ambiguity"], 0)

    def test_candidate_order_and_consistent_object_renaming_are_invariant(self):
        candidates, question, scene = fixture()
        baseline = derive_features(candidates, question, scene)
        self.assertEqual(baseline, derive_features(list(reversed(candidates)), question, scene))
        renamed = [replace(candidate, intent=replace(candidate.intent,
                   effects=tuple(replace(effect, subject="renamed") for effect in candidate.intent.effects)))
                   for candidate in candidates]
        renamed_scene = replace(scene, locations={"renamed": "supply", "blue": "supply"})
        self.assertEqual(baseline, derive_features(renamed, question, renamed_scene))


class SemanticModelContracts(unittest.TestCase):
    def setUp(self):
        self.rows = [row(.2, -.4, "a"), row(.5, 0, "b"), row(.8, .4, "c")]
        self.model = SemanticGainModel.train(self.rows)

    def test_negative_labels_and_estimates_are_retained(self):
        self.assertLess(self.model.score(self.rows[0]["features"], require_support=True), 0)
        self.assertEqual(self.model.metadata["label_range"]["min"], -.4)
        self.assertEqual(self.model.metadata["training_group_ids"], ["a", "b", "c"])
        self.assertTrue(self.model.metadata["label_provenance"]["loss_difference_checked"])

    def test_ood_diagnoses_feature_bounds_and_strict_score_rejects(self):
        features = dict(self.rows[-1]["features"], effect_disagreement=.95)
        support = self.model.support_check(features)
        self.assertFalse(support["supported"])
        self.assertEqual(support["out_of_range"]["effect_disagreement"],
                         {"value": .95, "min": .2, "max": .8})
        with self.assertRaises(ValueError):
            self.model.score(features, require_support=True)
        # An explicit diagnostic score remains possible without pretending it
        # has training support; policy integration must inspect support first.
        self.assertIsInstance(self.model.score(features), float)
        metrics = evaluate(self.model, [row(.95, .4, "new-family")])
        self.assertEqual(metrics["unsupported_sample_count"], 1)

    def test_missing_bounds_never_claims_training_support(self):
        artifact = self.model.to_dict()
        artifact["metadata"] = {"training_sample_count": 3}
        unknown = SemanticGainModel.from_dict(artifact)
        status = unknown.support_check(self.rows[0]["features"])
        self.assertFalse(status["supported"])
        self.assertEqual(status["reason"], "missing_training_bounds")
        with self.assertRaises(ValueError):
            unknown.score(self.rows[0]["features"], require_support=True)

    def test_roundtrip_preserves_predictions_and_support(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v2.json"
            self.model.save(path)
            loaded = SemanticGainModel.load(path)
            self.assertEqual(self.model.to_dict(), loaded.to_dict())
            for item in self.rows:
                self.assertEqual(self.model.score(item["features"]), loaded.score(item["features"]))
                self.assertEqual(self.model.support_check(item["features"]), loaded.support_check(item["features"]))

    def test_legacy_artifact_cannot_be_misloaded(self):
        artifact = self.model.to_dict()
        artifact["artifact_version"] = 1
        artifact["model_type"] = "standardized_ridge_potential_gain"
        with self.assertRaises(ValueError):
            SemanticGainModel.from_dict(artifact)
        with self.assertRaises(ValueError):
            GainModel.from_dict(self.model.to_dict())

    def test_labels_require_loss_difference_provenance(self):
        for mutation in ("missing", "wrong-kind", "wrong-difference"):
            data = copy.deepcopy(self.rows)
            if mutation == "missing":
                data[0].pop("label_provenance")
            elif mutation == "wrong-kind":
                data[0]["label_provenance"]["kind"] = "handwritten_placeholder"
            else:
                data[0]["potential_gain"] = .9
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                train(data)

    def test_private_targets_and_response_outcomes_are_not_training_predictors(self):
        original = copy.deepcopy(self.rows)
        for i, item in enumerate(original):
            item["private_target"] = {"object": "blue", "target": str(i)}
            item["repairability"] = i * .2
            item["query_seconds"] = 10 + i
        changed = copy.deepcopy(original)
        for item in changed:
            item["private_target"] = {"object": "red", "target": "elsewhere"}
            item["repairability"] = 1
            item["query_seconds"] = .01
        first, second = train(original), train(changed)
        self.assertEqual(first.to_dict(), second.to_dict())
        # Extra keys within the actual feature mapping, however, are rejected.
        changed[0]["features"]["private_target"] = 1
        with self.assertRaises(ValueError):
            train(changed)

    def test_connected_groups_never_cross_split(self):
        rows = [row(.1, 0, "a", speaker_id="s1"), row(.2, 0, "b", speaker_id="s1"),
                row(.4, .1, "c", speaker_id="s2"), row(.8, .2, "d", speaker_id="s3")]
        train_rows, test_rows = split_by_group(rows, seed=3, group_fields=("group_id", "speaker_id"))
        for field in ("group_id", "speaker_id"):
            self.assertFalse({item[field] for item in train_rows} & {item[field] for item in test_rows})

    def test_jsonl_validation_reports_line_and_keeps_source_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.jsonl"
            path.write_text("\n".join(json.dumps(item) for item in self.rows), encoding="utf-8")
            loaded = load_jsonl(path)
            self.assertEqual(loaded[0]["metadata"], self.rows[0]["metadata"])
            path.write_text(json.dumps(self.rows[0]) + "\n{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "labels.jsonl:2"):
                load_jsonl(path)


if __name__ == "__main__":
    unittest.main()
