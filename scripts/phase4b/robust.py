"""One-factor perturbations of the experimental material, using the original manifest."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.phase4.physics import jobs, run

from .measure import dump
from .regression import candidate
from .screen import factory
from .track import OUT

DIR = OUT / "perturb"


def work(item):
    t, e, _, v = item
    run(t, e, "low_cube", v, factory=factory, directory=DIR)
    with (
        np.load(DIR / f"{t}-{e}-low_cube-{v}.npz") as raw,
        np.load(candidate(t, e)) as ref,
    ):
        m = json.loads(str(raw["meta"]))
        b = json.loads(str(ref["meta"]))
        c = raw["cube"]
        pos = (
            np.linalg.norm(c[:, :, :3] - ref["cube"][:: m["stride"], :, :3], axis=2)
            * 1000
        )
        if v == "repeat":
            np.testing.assert_array_equal(raw["arm"], ref["arm"])
            np.testing.assert_array_equal(c, ref["cube"])
            assert m["terminal"] == b["terminal"]
        d = {
            "task": t,
            "episode": e,
            "variant": v,
            "changed": (b["terminal"][0] == "success")
            != (m["terminal"][0] == "success"),
            "peak_mm": float(pos.max()),
            "final_mm": float(pos[-1].max()),
            "terminal_tick_change": m["terminal"][1] - b["terminal"][1],
        }
        for j, s in enumerate(m["sides"]):
            k = m["roles"].index("green" if s == "left" else "red")
            for prefix, x in [
                ("base", ref["cube"][::8]),
                ("trial", c[:: 8 // m["stride"]]),
            ]:
                hit = np.flatnonzero(x[:, k, 16 + j] > 0)
                d[prefix + "_" + s] = int(hit[0]) if len(hit) else None
        return d


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True, parents=True)
    result = []
    records = jobs("robust")
    for start in range(0, len(records), 180):
        with ProcessPoolExecutor(5) as pool:
            result.extend(pool.map(work, records[start : start + 180]))
    dump("perturbations", result)
