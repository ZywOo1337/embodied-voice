import math
from pathlib import Path
import tempfile
import unittest
import wave

from embodied_voice.audio_noise import create_variant, deterministic_seed, inherited_provenance, mix_pcm16


class AudioNoiseTests(unittest.TestCase):
    def tone(self, amplitude=6000):
        return [round(amplitude * math.sin(2 * math.pi * 300 * i / 16000)) for i in range(16000)]

    def test_seeded_noise_is_reproducible_and_hits_measured_snr(self):
        for snr in (20, 10, 0):
            first, metadata = mix_pcm16(self.tone(), snr, seed=17)
            second, again = mix_pcm16(self.tone(), snr, seed=17)
            self.assertEqual(first, second)
            self.assertEqual(metadata, again)
            self.assertAlmostEqual(metadata["achieved_snr_db_after_quantization"], snr, delta=.01)
            self.assertEqual(metadata["snr_definition"], "full_waveform_RMS_including_silence")

    def test_common_scaling_prevents_clipping_without_changing_ratio(self):
        out, metadata = mix_pcm16(self.tone(32767), 0, seed=41)
        self.assertLess(metadata["joint_signal_noise_scale"], 1)
        self.assertLessEqual(max(abs(value) for value in out), 32760)
        self.assertEqual(metadata["clipped_sample_count"], 0)
        self.assertAlmostEqual(metadata["achieved_snr_db_after_quantization"], 0, delta=.001)

    def test_invalid_pcm_snr_and_seed_are_rejected(self):
        for samples in ([], [0] * 100, [float("nan")], [float("inf")], [1.5], [32768], [True]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                mix_pcm16(samples, 10, seed=3)
        for snr in (float("nan"), float("inf"), True, 81):
            with self.assertRaises(ValueError):
                mix_pcm16([1, 2], snr, seed=3)
        with self.assertRaises(ValueError):
            mix_pcm16([1, 2], 10, seed=True)

    def test_derivatives_inherit_the_original_group_and_split(self):
        original = {"id": "rec1", "source": "human", "source_group_id": "origin1", "split": "test"}
        metadata = inherited_provenance(original)
        self.assertEqual(metadata["source"], "human")
        self.assertEqual(metadata["source_group_id"], "origin1")
        self.assertEqual(metadata["split"], "test")
        self.assertFalse(metadata["source_authenticity_verified"])
        synthetic = inherited_provenance({"id": "tts", "source": "synthetic"})
        self.assertEqual(synthetic["source"], "synthetic")
        self.assertEqual(synthetic["source_group_id"], "tts")
        with self.assertRaises(ValueError):
            inherited_provenance({"id": "undeclared"})

    def test_seed_depends_on_original_and_condition(self):
        self.assertEqual(deterministic_seed("a" * 64, "snr10"), deterministic_seed("a" * 64, "snr10"))
        self.assertNotEqual(deterministic_seed("a" * 64, "snr10"), deterministic_seed("a" * 64, "snr0"))
        self.assertNotEqual(deterministic_seed("a" * 64, "snr10"), deterministic_seed("b" * 64, "snr10"))

    def test_actual_wav_variant_preserves_source_and_refuses_overwrite(self):
        from array import array
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original.wav"
            with wave.open(str(source), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(array("h", self.tone()).tobytes())
            original = source.read_bytes()
            clean = create_variant(source, root / "clean.wav", condition="clean")
            self.assertEqual(clean["source_sha256"], clean["variant_sha256"])
            noisy = create_variant(source, root / "noise.wav", condition="snr10", snr_db=10)
            self.assertNotEqual(noisy["source_sha256"], noisy["variant_sha256"])
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                create_variant(source, root / "noise.wav", condition="snr10", snr_db=10)


if __name__ == "__main__":
    unittest.main()
