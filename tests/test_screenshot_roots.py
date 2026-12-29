import gzip
import io
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alvarezgui import artifact_maintenance as maintenance
from alvarezgui import screenshot_roots as roots


def key(folder='1', digit='a'):
    return f"screenshots/sandbox_task_{folder * 32}/{digit * 64}-{digit * 32}.png"


class IdentityTest(unittest.TestCase):
    def test_list_head_precision_and_changes(self):
        stamp = datetime(2026, 11, 16, 13, 21, 7, 331000, tzinfo=UTC)
        listed = {'LastModified': stamp, 'Size': 51327, 'ETag': '"abc"'}
        head = {'LastModified': stamp.replace(microsecond=0), 'ContentLength': 51327, 'ETag': '"abc"'}
        cutoff = stamp + timedelta(days=1)
        self.assertTrue(maintenance._unchanged(listed, head, cutoff))
        self.assertTrue(maintenance._unchanged(listed, dict(head, LastModified=stamp), cutoff))
        self.assertFalse(maintenance._unchanged(listed, head, stamp))
        for change in [{'LastModified': stamp + timedelta(milliseconds=1)},
                       {'LastModified': stamp - timedelta(seconds=1)}, {'LastModified': None},
                       {'ETag': '"different"'}, {'ContentLength': 51326}, {'ContentLength': None}]:
            with self.subTest(change=change):
                self.assertFalse(maintenance._unchanged(listed, {**head, **change}, cutoff))
        for field in ('Size', 'ETag', 'LastModified'):
            self.assertFalse(maintenance._unchanged({k: v for k, v in listed.items() if k != field}, head, cutoff))
        self.assertFalse(maintenance._unchanged(dict(listed, ETag=''), dict(head, ETag=''), cutoff))


class ExternalRootsTest(unittest.TestCase):
    def test_relative_paths_escaped_uris_and_buffer_boundary(self):
        index = roots.ExternalRoots('alvarez')
        uri = ('s3://alvarez/' + key()).replace('/', r'\/')
        index.read(io.BytesIO(b' ' * (1024 * 1024 - 52) + uri.encode()))
        index.add(b'var/microvm/runs/sandbox_task_' + b'2' * 32 + b'/screen-1.png')
        index.add(b'screenshots%2Fsandbox_task_' + b'3' * 32 + b'%2F')
        index.add(Path(key('4', 'd')).name.encode())
        for i in '123':
            self.assertTrue(index.protects(key(i, 'b')))
        self.assertTrue(index.protects(key('4', 'd')))
        self.assertFalse(index.protects(key('4', 'e')))
        self.assertTrue(index.protects('screenshots/migration/legacy.png'))
        with self.assertRaisesRegex(RuntimeError, 'entire screenshot prefix'):
            index.read(io.BytesIO(b's3://alvarez/screenshots/'))

    def test_compressed_copy_and_failed_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'steps.copy.gz'
            archive.write_bytes(gzip.compress(key().encode()))
            index = roots._scan(root, root, 'alvarez')
            self.assertTrue(index.protects(key('1', 'e')))
            archive.write_bytes(b'not a gzip stream')
            with self.assertRaises(gzip.BadGzipFile):
                roots._scan(root, root, 'alvarez')
            with patch.object(roots.shutil, 'which', return_value='/bin/false'), \
                    self.assertRaisesRegex(RuntimeError, 'cannot decode'):
                roots._decode(archive, index)

    def test_required_sources_and_excluded_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            data, cfs = home / 'var', home / 'cfs'
            (data / 'backups').mkdir(parents=True)
            (data / 'minio').mkdir()
            (data / 'minio/ignored.json').write_text(key('9', 'f'))
            settings = SimpleNamespace(data_dir=data, minio_bucket='alvarez')
            for name in ('archives', 'datasets', 'h800-stage-data', 'worker-releases'):
                (home / ('alvarez-' + name)).mkdir()
            for name in ('data', 'runs', 'serving', 'checkpoints', 'merges'):
                (cfs / ('alvarez-' + name)).mkdir(parents=True)
            with patch.dict(os.environ, ALVAREZ_GC_HOME=str(home), ALVAREZ_CFS_ROOT=str(cfs)), \
                    patch.object(roots, '_test_database') as test_db:
                with self.assertRaises(FileNotFoundError):
                    roots.scan(settings)
                (cfs / 'alvarez-archives').mkdir()
                (cfs / 'alvarez-archives/train.jsonl').write_text(key())
                (home / 'alvarez-datasets/plan.json').write_text(key('2', 'b'))
                result = roots.scan(settings)
                test_db.assert_called_once_with(settings, result)
                self.assertTrue(result.protects(key()))
                self.assertTrue(result.protects(key('2', 'c')))
                self.assertFalse(result.protects(key('9', 'f')))
                self.assertEqual(result.files, 2)
