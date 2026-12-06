"""Contract checks for the released dataset and offline scorer."""

import base64
import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import Mock, patch

from .evaluate import dataset, matches, records, run, score

DATA = Path(__file__).resolve().parents[2] / "exports/craftax-understanding-v1"


class BenchmarkTest(unittest.TestCase):
    def test_release(self):
        splits = []
        for split, n in [("dev", 36), ("test", 72)]:
            args = Namespace(dataset=DATA, split=split)
            qs, _ = dataset(args, "questions")
            keys, _ = dataset(args, "key")
            self.assertEqual(keys.keys(), qs.keys())
            self.assertEqual(len(keys), 3 * n)
            ids = set()
            images = set()
            pairs = defaultdict(list)
            for cid, k in keys.items():
                q = qs[cid]
                self.assertEqual(set(q), {"id", "track", "image", "prompt"})
                self.assertEqual(q["track"], k["track"])
                ids.add(k["pair"])
                images.add(k["scene"])
                if q["image"]:
                    image = DATA / q["image"]
                    self.assertEqual(
                        hashlib.sha256(image.read_bytes()).hexdigest(), k["scene"]
                    )
                if k["track"] != "perception":
                    pairs[k["pair"], k["track"]].append(k["expected"]["yes"])
                if k["track"] == "stated_mechanics":
                    self.assertIsNone(q["image"])
            self.assertEqual(len(ids), n // 2)
            self.assertEqual(len(images), n)
            for labels in pairs.values():
                self.assertEqual(Counter(labels), {True: 1, False: 1})
            splits.append((ids, images))
        self.assertFalse(splits[0][0] & splits[1][0])
        self.assertFalse(splits[0][1] & splits[1][1])

    def test_runner_payload_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                dataset=DATA,
                split="dev",
                predictions=Path(tmp) / "run.jsonl",
                track=None,
                stride=0.25,
                endpoint="http://localhost/scene-probe",
                limit=1,
            )
            questions, _ = dataset(args, "questions")
            health = Mock()
            health.json.return_value = {"model": "demo"}
            reply = Mock()
            reply.json.return_value = {
                "model": "demo",
                "answer": '{"yes":true}',
                "completion_tokens": 4,
            }
            with (
                patch("requests.get", return_value=health),
                patch("requests.Session") as factory,
            ):
                session = factory.return_value.__enter__.return_value
                session.post.return_value = reply
                run(args)
                run(args)
                rows = records(args.predictions)
                self.assertEqual(list(rows), list(questions)[:2])
                self.assertEqual(session.post.call_count, 2)
                for cid, call in zip(rows, session.post.call_args_list, strict=True):
                    q = questions[cid]
                    payload = call.kwargs["json"]
                    self.assertEqual(set(payload), {"messages", "visual_stride"})
                    self.assertEqual(len(payload["messages"]), 1)
                    content = payload["messages"][0]["content"]
                    self.assertEqual(content[0], {"type": "text", "text": q["prompt"]})
                    if q["image"]:
                        self.assertEqual(
                            base64.b64decode(
                                content[1]["image_url"]["url"].split(",")[1]
                            ),
                            (DATA / q["image"]).read_bytes(),
                        )
                    else:
                        self.assertEqual(len(content), 1)
                args.stride = 1
                with self.assertRaises(ValueError):
                    run(args)

    def test_score_oracle_missing_and_wrong_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                dataset=DATA,
                split="test",
                track=None,
                predictions=Path(tmp) / "pred.jsonl",
            )
            keys, _ = dataset(args, "key")
            args.predictions.write_text(
                "".join(
                    json.dumps({"id": cid, "answer": row["expected"]}) + "\n"
                    for cid, row in keys.items()
                )
            )
            results, _ = score(args)
            for row in results.values():
                self.assertEqual(row["both_scenes_exact"]["accuracy"], 1)
                self.assertEqual(row["valid"], 72)
            cid = next(k for k, v in keys.items() if v["track"] == "visual_mechanics")
            args.predictions.write_text(
                json.dumps(
                    {"id": cid, "answer": {"yes": int(keys[cid]["expected"]["yes"])}}
                )
                + "\n"
            )
            results, _ = score(args)
            self.assertEqual(results["visual_mechanics"]["submitted"], 1)
            self.assertEqual(results["visual_mechanics"]["valid"], 0)
            self.assertEqual(
                results["visual_mechanics"]["exact"],
                {"correct": 0, "total": 72, "accuracy": 0},
            )
            self.assertTrue(matches({"up": "Crafting Table"}, "up", "crafting_table"))
            args.predictions.write_text('{"id":"unknown","answer":{}}\n')
            with self.assertRaises(ValueError):
                score(args)
            args.predictions.write_text('{"id":"x"}\n{"id":"x"}\n')
            with self.assertRaises(ValueError):
                records(args.predictions)


if __name__ == "__main__":
    unittest.main()
