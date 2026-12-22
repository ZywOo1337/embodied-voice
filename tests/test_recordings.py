from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

from embodied_voice.recordings import (
    CorpusError,
    attach_transcripts,
    character_error_rate,
    critical_word_errors,
    evaluate_transcripts,
    export_asr_jobs,
    generate_collection_plan,
    import_recording,
    lint_corpus,
)


class RecordingsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.corpus = self.root / "corpus"
        self.wav = self.root / "input.wav"
        self.write_wav(self.wav)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_wav(path: Path, amplitude: int = 1000):
        # Generated signals only exercise the importer; a source declaration
        # below does not turn this test signal into a human recording.
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(struct.pack("<h", amplitude) * 1600)

    def add(self, recording_id="rec01", **overrides):
        options = dict(recording_id=recording_id, speaker_id="spk01", session_id="sess01",
                       domain="board", utterance_kind="initial", source="human", split="train",
                       group_id=recording_id, reference_text="不要放左上角", target={"destination": "r1c3"},
                       annotation_status="verified", annotator_id="ann01")
        options.update(overrides)
        return import_recording(self.wav, self.corpus, **options)

    def transcripts(self, rows, name="transcripts.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_task_references_and_targets_are_only_in_private_plan(self):
        plan = generate_collection_plan(self.root / "plan", speaker_id="spk01", session_id="sess01")
        public = Path(plan["collection_manifest"]).read_text(encoding="utf-8")
        private = Path(plan["private_annotations"]).read_text(encoding="utf-8")
        self.assertEqual(plan["recording_count"], 16)
        self.assertFalse(plan["audio_recorded"])
        self.assertNotIn("reference_text", public)
        self.assertNotIn('"target"', public)
        self.assertIn("右上角", private)
        self.assertIn("task_card_only", private)
        self.assertIn('"reference_slots": null', private)
        with self.assertRaises(FileExistsError):
            generate_collection_plan(self.root / "plan", speaker_id="spk01", session_id="sess01")

    def test_import_validates_wav_and_keeps_private_labels_out_of_manifest_and_jobs(self):
        row = self.add()
        manifest_text = (self.corpus / "manifest.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("不要放左上角", manifest_text)
        self.assertNotIn('"reference_text"', manifest_text)
        self.assertNotIn('"target"', manifest_text)
        self.assertEqual((self.corpus / row["audio_path"]).read_bytes(), self.wav.read_bytes())
        with patch("embodied_voice.recordings._annotation", side_effect=AssertionError("ASR export accessed labels")):
            jobs = export_asr_jobs(self.corpus, self.root / "asr_jobs.jsonl")
        self.assertEqual(jobs[0]["sha256"], row["sha256"])
        serialized = json.dumps(jobs, ensure_ascii=False)
        for forbidden in ("reference_text", "reference_slots", "target", "annotation_file", "r1c3", "不要放左上角"):
            self.assertNotIn(forbidden, serialized)
        with self.assertRaises(FileExistsError):
            export_asr_jobs(self.corpus, self.root / "asr_jobs.jsonl")

    def test_exclusive_copy_rejects_reused_id_without_changing_bytes(self):
        row = self.add()
        path = self.corpus / row["audio_path"]
        before, manifest = path.read_bytes(), (self.corpus / "manifest.jsonl").read_text(encoding="utf-8")
        self.write_wav(self.wav, amplitude=2222)
        with self.assertRaises(FileExistsError):
            self.add()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual((self.corpus / "manifest.jsonl").read_text(encoding="utf-8"), manifest)

    def test_preexisting_audio_file_is_never_overwritten(self):
        destination = self.corpus / "recordings/sess01/spk01/rec01.wav"
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"existing user file")
        with self.assertRaises(FileExistsError):
            self.add()
        self.assertEqual(destination.read_bytes(), b"existing user file")
        self.assertFalse((self.corpus / "manifest.jsonl").exists())

    def test_missing_invalid_wav_and_path_traversal_are_rejected(self):
        self.wav.write_bytes(b"not a WAV")
        with self.assertRaises(ValueError):
            self.add()
        self.write_wav(self.wav)
        for bad_id in ("../escape", "x/y", "C:\\temp", "CON"):
            with self.subTest(bad_id=bad_id), self.assertRaises(CorpusError):
                self.add(recording_id=bad_id)
        with self.assertRaises(CorpusError):
            self.add(source="unknown")

    def test_verified_is_not_inferred_from_task_prompt(self):
        with self.assertRaises(CorpusError):
            self.add(annotator_id=None)
        self.add(annotation_status="draft", annotator_id=None)
        inputs = self.transcripts([{"recording_id": "rec01", "text": "不要放左上角"}])
        attached = self.root / "attached.jsonl"
        attach_transcripts(self.corpus, inputs, attached)
        report = evaluate_transcripts(self.corpus, attached)
        self.assertEqual(report["overall"]["evaluated_recordings"], 0)
        self.assertIsNone(report["overall"]["cer"])
        self.assertEqual(report["excluded_counts"]["unverified_annotation"], 1)

    def test_lint_detects_duplicate_audio_and_same_source_cross_split(self):
        self.add(source_group_id="original01")
        self.add("rec02", speaker_id="spk02", session_id="sess02", split="test", source_group_id="original01")
        report = lint_corpus(self.corpus)
        codes = {item["code"] for item in report["issues"]}
        self.assertFalse(report["ok"])
        self.assertIn("duplicate_audio", codes)
        self.assertIn("sha256_split_leakage", codes)
        self.assertIn("source_group_id_split_leakage", codes)

    def test_speaker_and_session_isolation_are_configurable(self):
        self.add()
        self.write_wav(self.wav, amplitude=2222)
        self.add("rec02", split="test", session_id="sess02")
        self.assertTrue(lint_corpus(self.corpus, isolate_speakers=False)["ok"])
        codes = {item["code"] for item in lint_corpus(self.corpus, isolate_speakers=True)["issues"]}
        self.assertIn("speaker_id_split_leakage", codes)
        # A reused globally unique session identifier is separately detectable.
        rows = [json.loads(line) for line in (self.corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        rows[1]["session_id"] = "sess01"
        (self.corpus / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.assertTrue(lint_corpus(self.corpus, isolate_sessions=False)["ok"])
        codes = {item["code"] for item in lint_corpus(self.corpus)["issues"]}
        self.assertIn("session_id_split_leakage", codes)

    def test_lint_and_export_detect_modified_audio(self):
        row = self.add()
        self.write_wav(self.corpus / row["audio_path"], amplitude=3333)
        codes = {item["code"] for item in lint_corpus(self.corpus)["issues"]}
        self.assertIn("hash_mismatch", codes)
        with self.assertRaises(CorpusError):
            export_asr_jobs(self.corpus, self.root / "jobs.jsonl")

    def test_lint_reports_missing_audio_and_duplicate_ids(self):
        row = self.add()
        (self.corpus / row["audio_path"]).unlink()
        with (self.corpus / "manifest.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row) + "\n")
        codes = {item["code"] for item in lint_corpus(self.corpus)["issues"]}
        self.assertIn("invalid_audio_or_metadata", codes)
        self.assertIn("duplicate_recording_id", codes)

    def test_missing_manifest_does_not_look_like_a_valid_corpus(self):
        self.assertFalse(lint_corpus(self.corpus)["ok"])
        self.assertEqual(lint_corpus(self.corpus)["issues"][0]["code"], "missing_manifest")
        with self.assertRaises(CorpusError):
            export_asr_jobs(self.corpus, self.root / "jobs.jsonl")

    def test_import_handles_existing_manifest_without_final_newline(self):
        self.add()
        path = self.corpus / "manifest.jsonl"
        path.write_text(path.read_text(encoding="utf-8").rstrip(), encoding="utf-8")
        self.write_wav(self.wav, amplitude=2222)
        self.add("rec02")
        self.assertEqual(lint_corpus(self.corpus)["statistics"]["recording_count"], 2)
        self.assertTrue(lint_corpus(self.corpus)["ok"])

    def test_mutating_only_private_status_does_not_make_reference_verified(self):
        row = self.add(annotation_status="unannotated")
        annotation_path = self.corpus / row["annotation_file"]
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        annotation["annotation_status"] = "verified"
        annotation_path.write_text(json.dumps(annotation), encoding="utf-8")
        inputs = self.transcripts([{"recording_id": "rec01", "text": "不要放左上角"}])
        attached = self.root / "attached.jsonl"
        attach_transcripts(self.corpus, inputs, attached)
        self.assertEqual(evaluate_transcripts(self.corpus, attached)["overall"]["evaluated_recordings"], 0)

    def test_attach_accepts_speech_adapter_json_without_copying_private_fields(self):
        row = self.add()
        path = self.root / "single_speech.json"
        path.write_text(json.dumps({"audio": {"sha256": row["sha256"]}, "text": "不要放右上角", "provider": "test_stub",
                                    "model": "test_stub", "reference_text": "hidden reference", "target": {"x": 1}}), encoding="utf-8")
        joined = attach_transcripts(self.corpus, path, self.root / "attached.jsonl")
        self.assertEqual(joined[0]["recording_id"], "rec01")
        self.assertEqual(joined[0]["text"], "不要放右上角")
        self.assertIsNone(joined[0]["acoustic_confidence"])
        self.assertNotIn("target", joined[0])
        self.assertNotIn("reference_text", joined[0])

    def test_attach_rejects_mismatched_unknown_and_ambiguous_joins(self):
        self.add()
        for result in ({"recording_id": "missing", "text": "x"},
                       {"recording_id": "rec01", "sha256": "0" * 64, "text": "x"},
                       {"text": "x"}, {"recording_id": "rec01", "text": None}):
            with self.subTest(result=result), self.assertRaises(CorpusError):
                attach_transcripts(self.corpus, self.transcripts([result]), self.root / "joined.jsonl")
        row = self.add("rec02")
        with self.assertRaises(CorpusError):
            attach_transcripts(self.corpus, self.transcripts([{"sha256": row["sha256"], "text": "x"}]), self.root / "joined.jsonl")

    def test_metrics_weight_characters_and_separate_human_and_synthetic_declarations(self):
        self.add(reference_text="不要放左上角")
        self.write_wav(self.wav, amplitude=2222)
        self.add("rec02", source="synthetic", reference_text="放右区")
        inputs = self.transcripts([{"recording_id": "rec01", "text": "不要放右上角"},
                                   {"recording_id": "rec02", "text": "放右区"}])
        attached = self.root / "attached.jsonl"
        attach_transcripts(self.corpus, inputs, attached)
        report = evaluate_transcripts(self.corpus, attached)
        self.assertEqual(report["statistics"]["source_counts"], {"human": 1, "synthetic": 1})
        self.assertAlmostEqual(report["overall"]["cer"], 1 / 9)
        self.assertAlmostEqual(report["by_source"]["human"]["cer"], 1 / 6)
        self.assertEqual(report["by_source"]["synthetic"]["cer"], 0)
        self.assertFalse(report["source_authenticity_verified"])
        self.assertIsNone(report["semantic_slot_accuracy"])
        self.assertGreater(report["overall"]["position"]["edits"], 0)

    def test_character_and_critical_metrics_do_not_invent_slots(self):
        self.assertEqual(character_error_rate("Ａ，左。", "a左")["edits"], 0)
        self.assertEqual(character_error_rate("不要放左边", "放右边")["edits"], 3)
        self.assertIsNone(character_error_rate("", "字")["error_rate"])
        critical = critical_word_errors("不要放左区", "放右区")
        self.assertEqual(critical["negation"]["deletions"], 1)
        self.assertEqual(critical["position"]["substitutions"], 1)
        self.assertIsNone(critical["semantic_slot_accuracy"])

    def test_missing_transcripts_and_errors_are_counted_not_perfect_scores(self):
        self.add()
        self.write_wav(self.wav, amplitude=2222)
        self.add("rec02")
        inputs = self.transcripts([{"recording_id": "rec01", "error": "backend unavailable"}])
        attached = self.root / "attached.jsonl"
        attach_transcripts(self.corpus, inputs, attached)
        report = evaluate_transcripts(self.corpus, attached)
        self.assertIsNone(report["overall"]["cer"])
        self.assertEqual(report["excluded_counts"], {"asr_error": 1, "missing_transcript": 1})


if __name__ == "__main__":
    unittest.main()
