import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from so101.utils.device import pick_device
from so101.utils.s3 import download_release


class UtilsTest(unittest.TestCase):
    def test_device_priority(self):
        torch = Mock()
        with patch.dict(sys.modules, torch=torch):
            for cuda, mps, expected in [
                (True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")
            ]:
                torch.cuda.is_available.return_value = cuda
                torch.backends.mps.is_available.return_value = mps
                self.assertEqual(pick_device(), expected)

    def test_verified_download_and_retry(self):
        client = Mock()
        entry = dict(path="videos/sample", key="lift/sample", size=3,
                     sha256=hashlib.sha256(b"abc").hexdigest())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            client.download_fileobj.side_effect = lambda bucket, key, out: out.write(b"bad")
            with self.assertRaisesRegex(ValueError, "failed verification"):
                download_release(client, "bucket", [entry], root)
            self.assertEqual(list((root / "videos").iterdir()), [])
            client.download_fileobj.side_effect = lambda bucket, key, out: out.write(b"abc")
            download_release(client, "bucket", [entry], root)
            download_release(client, "bucket", [entry], root)
            self.assertEqual(client.download_fileobj.call_count, 2)
            self.assertEqual((root / entry["path"]).read_bytes(), b"abc")
