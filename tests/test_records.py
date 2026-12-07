import asyncio
import tempfile
import unittest
from pathlib import Path
from craftax_rl.records import wait_for_records


class RecordPublicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_and_empty_records_are_not_ready(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.mkdir(); b.mkdir()
            (a / "rollout.pt").touch()
            self.assertEqual(await wait_for_records([a, b], timeout=0),
                             [str(a / "rollout.pt"), str(b / "rollout.pt")])

    async def test_waits_for_atomic_publication_of_every_record(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.mkdir(); b.mkdir()
            (a / "rollout.pt").write_bytes(b"complete")
            async def publish():
                await asyncio.sleep(.01)
                tmp = b / "rollout.pt.tmp"
                tmp.write_bytes(b"complete")
                tmp.replace(b / "rollout.pt")
            producer = asyncio.create_task(publish())
            self.assertEqual(await wait_for_records([a, b], timeout=1, poll=.005), [])
            await producer

    async def test_temporary_file_is_not_a_published_record(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "rollout.pt.tmp").write_bytes(b"incomplete")
            self.assertEqual(len(await wait_for_records([d], timeout=0)), 1)


if __name__ == "__main__":
    unittest.main()
