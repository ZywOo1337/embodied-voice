import json
from pathlib import Path
import tempfile
import unittest
import wave

from embodied_voice.public_asr import load_public_jobs, score_public_corpus
from embodied_voice.speech import validate_wav


class PublicAsrTests(unittest.TestCase):
    def test_public_jobs_validate_bytes_and_never_accept_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "sample.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "PCM"))
                audio.writeframes(b"\0\0" * 100)
            job = {"recording_id": "a", "speaker_id": "speaker1", "split": "test", "audio_path": str(wav), "sha256": validate_wav(wav).sha256}
            path = root / "public.jsonl"
            def write(row):
                path.write_text(json.dumps(row), encoding="utf-8")
            write(job)
            self.assertEqual(load_public_jobs(path)[0]["recording_id"], "a")
            write({**job, "reference_text": "左"})
            with self.assertRaisesRegex(ValueError, "Reference"):
                load_public_jobs(path)
            write({**job, "sha256": "changed"})
            with self.assertRaisesRegex(ValueError, "hash"):
                load_public_jobs(path)
            write({**job, "split": "train"})
            with self.assertRaisesRegex(ValueError, "test split"):
                load_public_jobs(path)

    def fixture(self):
        jobs = [{"recording_id": "a", "speaker_id": "s1", "sha256": "ha"},
                {"recording_id": "b", "speaker_id": "s2", "sha256": "hb"}]
        references = [{"recording_id": "a", "reference_text": "蓝色"},
                      {"recording_id": "b", "reference_text": "不要动"}]
        return jobs, references

    def test_empty_completed_decode_remains_deletion_error(self):
        jobs, references = self.fixture()
        transcripts = [{"recording_id": "a", "status": "ok", "sha256": "ha", "text": "蓝 色"},
                       {"recording_id": "b", "status": "ok", "sha256": "hb", "text": ""}]
        report = score_public_corpus(jobs, references, transcripts)
        self.assertEqual(report["empty_completed_decodes"], 1)
        self.assertEqual(report["overall_failure_as_empty"]["reference_characters"], 5)
        self.assertEqual(report["overall_failure_as_empty"]["cer"], 3 / 5)
        self.assertIsNone(report["semantic_task_success"])

    def test_technical_failures_not_removed_from_main_denominator(self):
        jobs, references = self.fixture()
        transcript = {"recording_id": "a", "status": "ok", "sha256": "ha", "text": "蓝色"}
        report = score_public_corpus(jobs, references, [transcript])
        self.assertEqual(report["decode_errors"], 1)
        self.assertEqual(report["overall_failure_as_empty"]["cer"], .6)
        self.assertEqual(report["completed_decodes_only"]["cer"], 0)
        self.assertEqual(report["details"][1]["error"], "missing_worker_output")

    def test_ids_and_audio_hashes_must_match(self):
        jobs, references = self.fixture()
        for transcripts in ([{"recording_id": "unknown", "status": "error"}],
                            [{"recording_id": "a", "status": "ok", "text": "蓝色", "sha256": "bad"}],
                            [{"recording_id": "a", "status": "error"}] * 2):
            with self.subTest(transcripts=transcripts), self.assertRaises(ValueError):
                score_public_corpus(jobs, references, transcripts)

    def test_speaker_cluster_intervals_are_reproducible_and_grouped(self):
        jobs, references = self.fixture()
        transcripts = [{"recording_id": "a", "status": "ok", "sha256": "ha", "text": "蓝色"},
                       {"recording_id": "b", "status": "ok", "sha256": "hb", "text": "不能动"}]
        first = score_public_corpus(jobs, references, transcripts, bootstrap_repeats=100)
        second = score_public_corpus(jobs, references, transcripts, bootstrap_repeats=100)
        self.assertEqual(first, second)
        self.assertEqual(first["speaker_cluster_bootstrap_95_percent"]["unit"], "whole_speaker_resampling")
        self.assertEqual(set(first["by_speaker"]), {"s1", "s2"})
        self.assertEqual(first["overall_failure_as_empty"]["cer"], 1 / 5)


if __name__ == "__main__":
    unittest.main()
