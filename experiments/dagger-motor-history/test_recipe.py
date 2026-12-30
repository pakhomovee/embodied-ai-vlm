"""Fast orchestration checks. Stand-ins for collection and training never touch a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import run


class RecipeTest(TestCase):
    def test_restart_and_lineage(self):
        with TemporaryDirectory() as name:
            storage = Path(name)
            stages = [storage / s for s in run.FOLDERS]
            parent, selection, canonical = stages
            for data in stages:
                for dirname in ("checkpoints", "reports"):
                    (data / dirname).mkdir(parents=True)
            variants = {name: storage / "code" / name for name in run.VARIANTS}
            invocations = []

            def checkpoint(data, r):
                return data / f"checkpoints/round-{r:04d}.pt"

            def evaluate(data, r):
                self.assertEqual(data, canonical)
                if r:
                    stage = parent if r < 9 else canonical
                    self.assertEqual(checkpoint(stage, r).read_text(), str(r))
                    self.assertEqual((stage / f"reports/train-{r:04d}.json").read_text(), str(r))
                if r == 9:
                    for stage in (selection, canonical):
                        self.assertEqual(run.digest(checkpoint(stage, 9)), run.digest(checkpoint(parent, 9)))
                invocations.append(("evaluate", r))

            def module(code, data, action, *args, **kwargs):
                if action in ("parity", "results"):
                    return
                r = 10 if action == "relabel" else args[0]
                invocations.append((action, r))
                if r >= 10:
                    self.assertEqual(kwargs["fork"], run.digest(checkpoint(parent, 9)))
                if r == 10 and action == "collect":
                    self.assertEqual(data, selection)
                    self.assertEqual(code, variants["selection"])
                elif r >= 10:
                    self.assertEqual(data, canonical)
                    self.assertEqual(code, run.TRAINER)
                else:
                    self.assertEqual(data, parent)
                    key = f"round{r}" if r <= 3 else "round4-9"
                    self.assertEqual(code, variants[key])
                if action == "train":
                    self.assertEqual(invocations[-2], ("domains", r))
                    checkpoint(data, r).write_text(str(r))
                    (data / f"reports/train-{r:04d}.json").write_text(str(r))

            with (patch.object(run, "simulator"), patch.object(run, "prepare", return_value=variants),
                  patch.object(run, "module", side_effect=module),
                  patch.object(run, "evaluate", side_effect=evaluate)):
                run.train(storage, stages, 16)
                self.assertEqual([r for name, r in invocations if name == "evaluate"], list(range(17)))
                r10 = [op for op, r in invocations if r == 10]
                self.assertEqual(r10, ["collect", "relabel", "domains", "train", "evaluate", "coverage_physical"])
                invocations.clear()
                run.train(storage, stages, 17)
                update_calls = [(op, r) for op, r in invocations if op not in ("evaluate", "coverage_physical")]
                self.assertEqual(update_calls, [("collect", 17), ("domains", 17), ("train", 17)])
                checkpoint(selection, 9).write_text("another branch")
                with self.assertRaisesRegex(ValueError, "Conflicting files"):
                    run.train(storage, stages, 10)

    def test_stop_before_launch(self):
        with TemporaryDirectory() as name, patch.object(run.subprocess, "run") as invocation:
            storage = Path(name)
            (storage / "STOP").touch()
            with self.assertRaisesRegex(SystemExit, "Stop requested"):
                run.execute(run.TRAINER, storage / run.FOLDERS[0], ["-m", "scripts.collect"], gpu=True)
            invocation.assert_not_called()


if __name__ == "__main__":
    main()
