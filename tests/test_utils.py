import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from so101.data.lerobot_download import download_lerobot_release, verify_bc_release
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

    def test_lerobot_subset_reuses_verified_files_and_repairs_corruption(self):
        objects = {"manifest.json": b"{}", "sim/lift/data.parquet": b"simulated",
                   "sim/stack/data.parquet": b"stacking", "real/lift/data.parquet": b"recorded"}
        checksums = "".join(f"{hashlib.sha256(data).hexdigest()}  {path}\n"
                            for path, data in objects.items()).encode()
        objects["SHA256SUMS"] = checksums
        client = Mock()
        client.download_fileobj.side_effect = lambda bucket, key, out: out.write(objects[key.removeprefix("v3/")])
        progress = Mock()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "pinned release"):
                download_lerobot_release(client, "bucket", "v3", root, [("sim", "lift")],
                                         checksums_sha256="0" * 64)
            self.assertEqual(list(root.iterdir()), [])
            count = download_lerobot_release(client, "bucket", "v3", root, [("sim", "lift")],
                                             workers=2, progress=progress,
                                             checksums_sha256=hashlib.sha256(checksums).hexdigest())
            self.assertEqual(count, 2)
            self.assertEqual(progress.call_args.args, (2, 2))
            self.assertEqual((root / "SHA256SUMS").read_bytes(), checksums)
            self.assertEqual((root / "sim/lift/data.parquet").read_bytes(), b"simulated")
            self.assertFalse((root / "sim/stack").exists())
            self.assertFalse((root / "real").exists())

            with patch("so101.config.compose_run") as config:
                cfg = config.return_value.bc_release
                cfg.prefix = "v3"
                cfg.checksums_sha256 = hashlib.sha256(checksums).hexdigest()
                self.assertEqual(verify_bc_release(root, ["lift"]), 2)
                with self.assertRaisesRegex(ValueError, "Missing or invalid"):
                    verify_bc_release(root, ["lift", "stack"])
                (root / "sim/lift/data.parquet").write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    verify_bc_release(root, ["lift"])
            client.reset_mock()
            download_lerobot_release(client, "bucket", "v3", root, [("sim", "lift")], workers=2)
            self.assertEqual([call.args[1] for call in client.download_fileobj.call_args_list],
                             ["v3/SHA256SUMS", "v3/sim/lift/data.parquet"])

    def test_lerobot_rejects_missing_collection_and_unsafe_manifest(self):
        client = Mock()
        digest = hashlib.sha256(b"{}").hexdigest()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for entry, error in (("manifest.json", "missing from SHA256SUMS"),
                                 ("sim/lift/../../outside", "Invalid or duplicate SHA256SUMS path")):
                client.reset_mock()
                client.download_fileobj.side_effect = lambda bucket, key, out: out.write(f"{digest}  {entry}\n".encode())
                with self.assertRaisesRegex(ValueError, error):
                    download_lerobot_release(client, "bucket", "v3", root, [("sim", "lift")])
                self.assertEqual(client.download_fileobj.call_count, 1)
                self.assertEqual(list(root.iterdir()), [])
