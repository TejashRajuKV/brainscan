"""Exercise the download cache without using GitHub or loading PyTorch."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.models import checkpoints as cp


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "kaggle_cnn_unique_clean_s42_f0_best.pt"
        self.enterContext(patch.object(cp, "DIRECTORY", self.folder))
        self.enterContext(patch.dict(cp.CHECKSUMS, {self.path.name: hashlib.sha256(b"ok").hexdigest()}))
        self.fetch = self.enterContext(patch.object(cp, "urlopen"))

    def test_download_once_and_reuse(self):
        self.fetch.return_value = io.BytesIO(b"ok")
        self.assertEqual(cp.ensure_checkpoint("cnn"), self.path)
        self.assertEqual(cp.ensure_checkpoint("cnn").read_bytes(), b"ok")
        self.fetch.assert_called_once_with(f"{cp.BASE_URL}/{self.path.name}", timeout=90)

    def test_keep_existing_custom_weights(self):
        self.path.write_bytes(b"my model")
        with self.assertRaises(ValueError):
            cp.ensure_checkpoint("cnn")
        self.assertEqual(self.path.read_bytes(), b"my model")
        self.fetch.assert_not_called()

    def test_corrupt_transfer_leaves_no_partial_file(self):
        self.fetch.return_value = io.BytesIO(b"incomplete")
        with self.assertRaises(ValueError):
            cp.ensure_checkpoint("cnn")
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_unknown_model_never_downloads(self):
        with self.assertRaises(ValueError):
            cp.ensure_checkpoint("../unknown")
        self.fetch.assert_not_called()

    def test_extra_seed_assets_use_new_release_and_reuse_verified_files(self):
        for seed in (123, 2026):
            filename = f'kaggle_cnn_unique_clean_s{seed}_f0_best.pt'
            digest = hashlib.sha256(b'ok').hexdigest()
            with patch.object(cp, 'seed_digests', return_value={filename: digest}):
                self.fetch.reset_mock()
                self.fetch.return_value = io.BytesIO(b'ok')
                self.assertEqual(cp.seed_checkpoint('cnn', seed), self.folder / filename)
                self.assertEqual(cp.seed_checkpoint('cnn', seed).read_bytes(), b'ok')
                self.fetch.assert_called_once_with(f"{cp.EXTRA_URL}/{filename}", timeout=90)

    def test_extra_seed_rejects_invalid_download(self):
        self.fetch.return_value = io.BytesIO(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            cp.seed_checkpoint('cnn', 123)
        self.assertEqual(list(self.folder.iterdir()), [])
