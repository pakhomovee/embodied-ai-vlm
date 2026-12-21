"""One fixed cube material across all three tasks. No default changes."""

from concurrent.futures import ProcessPoolExecutor

from scripts.phase4.physics import run

from .screen import PILOT, factory
from .track import OUT, keys


def work(key):
    task, e = key
    if task == "sort" and e in PILOT:
        return
    run(task, e, "low_cube", factory=factory, directory=OUT / "regression")


def candidate(t, e):
    return (
        OUT
        / ("pilot" if t == "sort" and e in PILOT else "regression")
        / f"{t}-{e}-low_cube-base.npz"
    )


if __name__ == "__main__":
    (OUT / "regression").mkdir(exist_ok=True)
    jobs = sorted(keys(), key=lambda k: k[1] % 5 != 3)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(work, jobs))
