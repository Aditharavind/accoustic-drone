"""Verify the restored export layout locally, including HF snapshot symlinks."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from restore_features import REPO, verify, member


class TestRestore(unittest.TestCase):
    def setUp(self):
        space = tempfile.TemporaryDirectory()
        self.addCleanup(space.cleanup)
        root = Path(space.name) / ('datasets--' + REPO.replace('/', '--'))
        self.snap = root / 'snapshots' / ('a' * 40)
        self.blobs = root / 'blobs'
        self.blobs.mkdir(parents=True)
        self.data = self.snap / 'hybrid'
        self.data.mkdir(parents=True)
        digest = hashlib.sha256(b'matched').hexdigest()
        self.blob = self.blobs / digest
        self.blob.write_bytes(b'matched')
        (self.data / 'SHA256SUMS').write_text(digest + '  hybrid/test.npz\n')

    def test_direct(self):
        path = self.data / 'test.npz'
        path.write_bytes(b'matched')
        verify(self.snap, 'hybrid')
        path.write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            verify(self.snap, 'hybrid')

    def test_snapshot(self):
        path = self.data / 'test.npz'
        path.symlink_to(self.blob)
        verify(self.snap, 'hybrid')
        with self.assertRaises(ValueError):
            member(self.snap, 'hybrid', 'hybrid/../hybrid/test.npz')
        path.unlink()
        path.symlink_to(__file__)
        with self.assertRaises(ValueError):
            verify(self.snap, 'hybrid')


if __name__ == '__main__':
    unittest.main()
