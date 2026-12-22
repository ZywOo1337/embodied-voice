from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

from embodied_voice.recording_cli import register_commands
from embodied_voice.recordings import CorpusError, import_recording
from embodied_voice.speech import SpeechRecognitionError, Transcript, validate_wav


class RecordingCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.corpus = self.root / "corpus"
        self.wav = self.root / "generated_test_signal.wav"
        # Purely generated fixture: it never represents human-speech evidence.
        with wave.open(str(self.wav), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(struct.pack("<h", 1000) * 1600)
        self.parser = argparse.ArgumentParser()
        register_commands(self.parser.add_subparsers(dest="command", required=True), self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def run_command(self, *argv):
        args = self.parser.parse_args([str(value) for value in argv])
        output = io.StringIO()
        with redirect_stdout(output):
            status = args.func(args)
        return status, json.loads(output.getvalue())

    def add(self, recording_id="rec01", **overrides):
        metadata = dict(recording_id=recording_id, speaker_id="spk01", session_id="sess01",
                        domain="board", utterance_kind="initial", source="synthetic", split="train",
                        group_id=recording_id, reference_text="不要放左上角", annotation_status="verified",
                        annotator_id="ann01")
        metadata.update(overrides)
        return import_recording(self.wav, self.corpus, **metadata)

    def rows(self, path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]

    def test_collection_plan_and_import_metadata_preserve_source_and_unannotated_default(self):
        status, plan = self.run_command("collection-plan", "--output", self.root / "plan", "--speaker-id", "spk01",
                                       "--session-id", "sess01", "--domains", "sorting", "--source", "synthetic")
        self.assertEqual(status, 0)
        self.assertFalse(plan["audio_recorded"])
        public = self.rows(plan["collection_manifest"])
        self.assertTrue(all(row["source"] == "synthetic" for row in public))
        metadata = dict(recording_id="rec01", speaker_id="spk01", session_id="sess01", domain="board",
                        utterance_kind="initial", source="synthetic", split="unassigned", group_id="rec01")
        path = self.root / "metadata.json"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        status, record = self.run_command("import-recording", "--wav", self.wav, "--corpus-dir", self.corpus,
                                         "--metadata", path, "--domain", "sorting")
        self.assertEqual(status, 0)
        self.assertEqual(record["domain"], "sorting")
        self.assertEqual(record["source"], "synthetic")
        self.assertEqual(record["annotation_status"], "unannotated")
        annotation = json.loads((self.corpus / record["annotation_file"]).read_text(encoding="utf-8"))
        self.assertIsNone(annotation["reference_text"])
        with self.assertRaises(FileExistsError):
            self.run_command("import-recording", "--wav", self.wav, "--corpus-dir", self.corpus, "--metadata", path)

    def test_import_requires_explicit_origin_and_rejects_unexpected_metadata(self):
        metadata = dict(recording_id="rec01", speaker_id="spk01", session_id="sess01", domain="board",
                        utterance_kind="initial", split="unassigned", group_id="rec01")
        path = self.root / "metadata.json"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(CorpusError, "source"):
            self.run_command("import-recording", "--wav", self.wav, "--corpus-dir", self.corpus, "--metadata", path)
        metadata.update(source="synthetic", arbitrary_private_field="not permitted")
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(CorpusError, "Unsupported"):
            self.run_command("import-recording", "--wav", self.wav, "--corpus-dir", self.corpus, "--metadata", path)
        self.assertFalse(self.corpus.exists())

    def test_public_jobs_and_batch_never_access_private_annotations(self):
        self.add()
        self.add("rec02", split="test")
        jobs_path = self.root / "jobs.jsonl"
        transcript_path = self.root / "results.jsonl"
        audio = validate_wav(self.wav)
        fake = Transcript("测试结果", "mock_test_only", "mock", "generated_fixture_test_only", audio)
        with patch("embodied_voice.recordings._annotation", side_effect=AssertionError("private labels accessed")), \
                patch("embodied_voice.recording_cli._make_recognizer") as factory:
            factory.return_value.transcribe.return_value = fake
            status, result = self.run_command("asr-jobs", "--corpus-dir", self.corpus, "--output", jobs_path,
                                              "--split", "test")
            self.assertEqual(status, 0)
            self.assertEqual(result["job_count"], 1)
            status, result = self.run_command("transcribe-corpus", "--corpus-dir", self.corpus, "--output", transcript_path,
                                              "--split", "test")
        self.assertEqual(status, 0)
        self.assertFalse(result["private_annotations_used"])
        self.assertEqual(factory.return_value.transcribe.call_count, 1)
        jobs, rows = self.rows(jobs_path), self.rows(transcript_path)
        self.assertEqual(rows[0]["recording_id"], "rec02")
        self.assertEqual(rows[0]["source"], "synthetic")
        self.assertIsNone(rows[0]["acoustic_confidence"])
        self.assertEqual(factory.return_value.transcribe.call_args.args[0], jobs[0]["audio_path"])
        for forbidden in ("reference_text", "reference_slots", "target", "annotation_file", "不要放左上角"):
            self.assertNotIn(forbidden, json.dumps(rows, ensure_ascii=False))

    def test_batch_worker_errors_are_individual_rows_and_later_jobs_continue(self):
        self.add()
        self.add("rec02")
        self.add("rec03")
        path = self.root / "batch.jsonl"
        transcript = Transcript("结果", "mock_test_only", "mock", "generated_fixture_test_only", validate_wav(self.wav))
        with patch("embodied_voice.recording_cli._make_recognizer") as factory:
            factory.return_value.transcribe.side_effect = [SpeechRecognitionError("worker failed"), transcript,
                                                          SpeechRecognitionError("worker timed out")]
            status, summary = self.run_command("transcribe-corpus", "--corpus-dir", self.corpus, "--output", path)
        self.assertEqual(status, 1)
        self.assertEqual(summary["transcribed"], 1)
        self.assertEqual(summary["errors"], 2)
        rows = self.rows(path)
        self.assertEqual([row["recording_id"] for row in rows], ["rec01", "rec02", "rec03"])
        self.assertIn("worker failed", rows[0]["error"])
        self.assertEqual(rows[1]["text"], "结果")
        self.assertNotIn("text", rows[2])

    def test_missing_backend_and_changed_wav_hash_never_become_success(self):
        self.add()
        path = self.root / "backend_error.jsonl"
        with patch("embodied_voice.recording_cli._make_recognizer", side_effect=SpeechRecognitionError("missing local model")):
            status, summary = self.run_command("transcribe-corpus", "--corpus-dir", self.corpus, "--output", path)
        self.assertEqual(status, 1)
        self.assertEqual(summary["errors"], 1)
        self.assertIn("missing local model", self.rows(path)[0]["error"])
        audio = validate_wav(self.wav)
        from dataclasses import replace
        transcript = Transcript("wrong audio", "mock", "mock", "test", replace(audio, sha256="0" * 64))
        with patch("embodied_voice.recording_cli._make_recognizer") as factory:
            factory.return_value.transcribe.return_value = transcript
            status, _ = self.run_command("transcribe-corpus", "--corpus-dir", self.corpus,
                                         "--output", self.root / "hash_error.jsonl")
        self.assertEqual(status, 1)
        self.assertIn("hash differs", self.rows(self.root / "hash_error.jsonl")[0]["error"])

    def test_batch_refuses_existing_output_before_loading_or_decoding(self):
        self.add()
        path = self.root / "keep.jsonl"
        path.write_text("existing evidence\n", encoding="utf-8")
        with patch("embodied_voice.recording_cli._make_recognizer") as factory, self.assertRaises(FileExistsError):
            self.run_command("transcribe-corpus", "--corpus-dir", self.corpus, "--output", path)
        factory.assert_not_called()
        self.assertEqual(path.read_text(encoding="utf-8"), "existing evidence\n")

    def test_default_vosk_environment_and_explicit_funasr_model_contract(self):
        self.add()
        with patch("embodied_voice.vosk_speech.VoskLocalRecognizer", side_effect=SpeechRecognitionError("test constructor")) as factory:
            self.run_command("transcribe-corpus", "--corpus-dir", self.corpus, "--output", self.root / "default.jsonl")
        arguments = factory.call_args
        self.assertEqual(arguments.args[0], self.root / "models" / "vosk-model-small-cn-0.22")
        self.assertIn(".venv-asr", str(arguments.kwargs["python_executable"]))
        status, _ = self.run_command("transcribe-corpus", "--corpus-dir", self.corpus, "--backend", "funasr",
                                     "--output", self.root / "funasr_error.jsonl")
        self.assertEqual(status, 1)
        self.assertIn("--model-dir", self.rows(self.root / "funasr_error.jsonl")[0]["error"])

    def test_lint_and_score_use_guarded_attachment_and_keep_synthetic_separate(self):
        self.add()
        status, lint = self.run_command("lint-corpus", "--corpus-dir", self.corpus)
        self.assertEqual(status, 0)
        self.assertEqual(lint["statistics"]["source_counts"], {"synthetic": 1})
        transcripts = self.root / "transcripts.jsonl"
        transcripts.write_text(json.dumps({"recording_id": "rec01", "text": "不要放右上角"}, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        attached = self.root / "attached.jsonl"
        output = self.root / "score.json"
        status, summary = self.run_command("score-corpus", "--corpus-dir", self.corpus, "--transcripts", transcripts,
                                           "--attached", attached, "--output", output)
        self.assertEqual(status, 0)
        self.assertFalse(summary["source_authenticity_verified"])
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["by_source"]["human"]["evaluated_recordings"], 0)
        self.assertEqual(report["by_source"]["synthetic"]["evaluated_recordings"], 1)
        self.assertAlmostEqual(report["overall"]["cer"], 1 / 6)
        self.assertIsNone(report["semantic_slot_accuracy"])
        before = output.read_bytes()
        unused_attachment = self.root / "unused_attachment.jsonl"
        with self.assertRaises(FileExistsError):
            self.run_command("score-corpus", "--corpus-dir", self.corpus, "--transcripts", transcripts,
                             "--attached", unused_attachment, "--output", output)
        self.assertFalse(unused_attachment.exists())
        self.assertEqual(output.read_bytes(), before)
        status, _ = self.run_command("score-corpus", "--corpus-dir", self.corpus,
                                     "--attached", attached, "--output", self.root / "rescored.json")
        self.assertEqual(status, 0)


if __name__ == "__main__":
    unittest.main()
