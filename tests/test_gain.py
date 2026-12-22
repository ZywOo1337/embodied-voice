"""Checks mathematical behavior, provenance and label/group isolation."""

from pathlib import Path
import json
import math
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodied_voice.gain import FEATURE_NAMES, GainModel, evaluate, feature_vector, load_jsonl, split_by_group, train


def row(index, values, label=0.0, **extra):
    return {
        "id": f"test_{index}",
        "group_id": f"group_{index}",
        "features": dict(zip(FEATURE_NAMES, values)),
        "potential_gain": label,
        "metadata": {"synthetic": True, "source": "unittest_constructed_function"},
        **extra,
    }


class GainTests(unittest.TestCase):
    def test_known_linear_function_fits_held_out_inputs(self):
        rng = random.Random(19)
        weights = (0.1, 0.7, 0.3, -0.2, 0.15, -0.06, 0.02)
        records = []
        for i in range(120):
            values = [rng.uniform(-1, 1) for _ in FEATURE_NAMES]
            label = 0.12 + sum(weight * value for weight, value in zip(weights, values))
            records.append(row(i, values, label))
        model = train(records[:100], regularization=1e-8, seed=19)
        self.assertLess(evaluate(model, records[100:])["mean_squared_error"], 1e-12)

    def test_train_only_standardization_and_group_split(self):
        data = [row(i, [float(i)] * len(FEATURE_NAMES), group_id=f"audio_{i // 2}") for i in range(16)]
        training, testing = split_by_group(data, test_fraction=0.25, seed=7)
        self.assertEqual(len(training) + len(testing), len(data))
        self.assertFalse({x["group_id"] for x in training} & {x["group_id"] for x in testing})
        self.assertEqual(split_by_group(data, seed=7), split_by_group(data, seed=7))
        model = train(training)
        expected = sum(x["features"][FEATURE_NAMES[0]] for x in training) / len(training)
        self.assertAlmostEqual(model.means[0], expected)

    def test_overlapping_group_fields_cannot_indirectly_leak(self):
        data = [
            row(0, [0.0] * 7, group_id="audio_a", speaker_id="speaker_a"),
            row(1, [0.1] * 7, group_id="audio_a", speaker_id="speaker_b"),
            row(2, [0.2] * 7, group_id="audio_b", speaker_id="speaker_b"),
            row(3, [0.3] * 7, group_id="audio_c", speaker_id="speaker_c"),
        ]
        training, testing = split_by_group(data, group_fields=("group_id", "speaker_id"))
        for field in ("group_id", "speaker_id"):
            self.assertFalse({x[field] for x in training} & {x[field] for x in testing})
        self.assertIn(len(testing), (1, 3))

    def test_single_group_is_not_split(self):
        records = [row(i, [0.0] * 7, group_id="same_audio") for i in range(4)]
        with self.assertRaisesRegex(ValueError, "independent groups"):
            split_by_group(records)

    def test_roundtrip_preserves_predictions_and_provenance(self):
        data = [row(i, [i / 10.0] * 7, i / 20.0) for i in range(10)]
        model = train(data, seed=5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gain.json"
            model.save(path)
            loaded = GainModel.load(path)
            self.assertEqual(loaded.score(data[3]["features"]), model.score(data[3]["features"]))
            self.assertEqual(loaded.metadata["training_sample_count"], 10)
            self.assertTrue(loaded.metadata["all_synthetic"])
            self.assertEqual(loaded.metadata["seed"], 5)

    def test_annotation_fields_cannot_be_inference_features(self):
        record = row(0, [0.1] * 7, 0.8, target="private_ground_truth")
        model = train([record])
        with self.assertRaisesRegex(ValueError, "unknown"):
            model.score(record)
        contaminated = dict(record["features"], potential_gain=0.8)
        with self.assertRaisesRegex(ValueError, "unknown"):
            model.score(contaminated)
        contaminated = dict(record["features"], target_id="object_1")
        with self.assertRaisesRegex(ValueError, "unknown"):
            train([dict(record, features=contaminated)])

    def test_invalid_features_labels_and_artifacts_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf, True, "0.2"):
            features = [0.0] * 7
            features[0] = value
            with self.assertRaises(ValueError):
                feature_vector(features)
        with self.assertRaises(ValueError):
            feature_vector([0.0] * 6)
        with self.assertRaises(ValueError):
            train([row(0, [0.0] * 7, math.nan)])
        with self.assertRaises(ValueError):
            train([row(0, [0.0] * 7)], regularization=-1)
        with self.assertRaises(ValueError):
            train([dict(row(0, [0.0] * 7), metadata={"source": "unspecified"})])
        artifact = train([row(0, [0.0] * 7)]).to_dict()
        artifact["feature_names"] = ["target_id"] * 7
        with self.assertRaises(ValueError):
            GainModel.from_dict(artifact)

    def test_negative_labels_are_preserved(self):
        model = train([row(0, [0.0] * 7, -0.4)])
        self.assertAlmostEqual(model.score([0.0] * 7), -0.4)

    def test_jsonl_reports_bad_line_and_synthetic_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_text(json.dumps(row(0, [0.0] * 7)) + "\n{broken}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rows.jsonl:2"):
                load_jsonl(path)
        fixture = Path(__file__).resolve().parents[1] / "data" / "gain_examples.synthetic.jsonl"
        data = load_jsonl(fixture)
        self.assertGreaterEqual(len(data), 30)
        self.assertTrue(all(x["metadata"]["synthetic"] for x in data))
        self.assertTrue(any(x["potential_gain"] < 0 for x in data))
        self.assertTrue(any(x["features"]["word_error_gain"] >= 2 and x["potential_gain"] == 0 for x in data))
        training, testing = split_by_group(data, seed=17)
        report = evaluate(train(training), testing)
        self.assertEqual(report["evidence_scope"], "synthetic_fixture_only")
        self.assertFalse(report["robot_or_asr_validation"])


if __name__ == "__main__":
    unittest.main()
