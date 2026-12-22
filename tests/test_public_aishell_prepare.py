import io
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools.prepare_public_aishell import parse_references, prepare, validated_wav_members


class PublicAishellPreparationTests(unittest.TestCase):
    def test_original_ids_speakers_and_provider_references_are_retained(self):
        rows = parse_references('Audio:FILE,Text:LABEL\nsubset/wav/test/BAC009S0764W0179.wav,测 试 文 本\n'.encode('utf-8'))
        self.assertEqual(rows[0]['recording_id'], 'BAC009S0764W0179')
        self.assertEqual(rows[0]['speaker_id'], 'S0764')
        self.assertEqual(rows[0]['reference_text'], '测 试 文 本')

    def test_empty_duplicate_and_unknown_provider_ids_are_rejected(self):
        prefix = 'Audio:FILE,Text:LABEL\n'
        for body in ('', 'bad.wav,text\n', 'BAC009S0764W0179.wav,\n',
                     'BAC009S0764W0179.wav,one\nBAC009S0764W0179.wav,two\n'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse_references((prefix + body).encode('utf-8'))

    def archive(self, entries):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            for name in entries:
                if isinstance(name, str):
                    info = zipfile.ZipInfo('placeholder')
                    info.filename = name
                else:
                    info = name
                archive.writestr(info, b'test-only-not-real-audio')
        buffer.seek(0)
        return zipfile.ZipFile(buffer)

    def test_unsafe_paths_and_symlinks_are_rejected_even_for_non_audio(self):
        for path in ('../escape.txt', '/absolute.txt', 'C:/drive.txt', 'folder\\backslash.txt'):
            with self.subTest(path=path), self.archive([path]) as archive, self.assertRaises(ValueError):
                validated_wav_members(archive)
        info = zipfile.ZipInfo('link.txt')
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.archive([info]) as archive, self.assertRaises(ValueError):
            validated_wav_members(archive)

    def test_original_basename_cannot_collide_across_archive_directories(self):
        name = 'BAC009S0764W0179.wav'
        with self.archive(['a/' + name, 'b/' + name]) as archive, self.assertRaises(ValueError):
            validated_wav_members(archive)
        with self.archive(['safe/' + name]) as archive:
            self.assertEqual(set(validated_wav_members(archive)), {name})

    def test_existing_snapshot_is_refused_before_any_network_request(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / 'keep.txt'
            sentinel.write_text('unchanged')
            with patch('tools.prepare_public_aishell.fetch', side_effect=AssertionError('network must not run')):
                with self.assertRaises(FileExistsError):
                    prepare(directory)
            self.assertEqual(sentinel.read_text(), 'unchanged')


if __name__ == '__main__':
    unittest.main()
