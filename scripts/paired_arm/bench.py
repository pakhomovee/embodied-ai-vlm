import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from scripts.phase4.physics import jobs, run

from .common import OUT, environment

folder = OUT / "ticks"


def worker(batch):
    subprocess.run(
        [sys.executable, "-m", "scripts.paired_arm.bench", json.dumps(batch)],
        check=True,
    )


if __name__ == "__main__":
    folder.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        for t, e, k, v in json.loads(sys.argv[1]):
            run(t, e, k, v, factory=environment, directory=folder, project=k == "B4")
    else:
        todo = [
            ("sort", e, k, "base")
            for e in [1, 51, 6, 56, 11, 61, 16, 66]
            for k in ["B1", "B3", "B4"]
        ]
        todo += [
            (t, e, "B2", v)
            for t, e, k, v in jobs("nominal") + jobs("robust")
            if k == "3b"
        ]
        todo = [
            a for a in todo if not (folder / ("{}-{}-{}-{}.npz".format(*a))).exists()
        ]
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(worker, [todo[i : i + 7] for i in range(0, len(todo), 7)]))
