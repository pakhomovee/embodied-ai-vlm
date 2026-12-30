"""Check matched episode traces and export one row per start."""
import csv
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
cases = {"lift": [0, 13, 16, 28, 35], "stack": [22, 37, 75], "sort": [4, 36, 93]}
right = [-1.50868457, 1.93249779, -10.90722419, -2.36811387, .58268914, 0.]
left = [-2.93096815, -.79618778, -5.55842213, .22674563, -.12274193, 0.]
rows = []
traces = []
for task, ids in cases.items():
    for i in ids:
        row = {"task": task, "start": i}
        start = None
        for mode, label in [("direct", "unwrapped"), ("B", "fixed_offsets")]:
            path = here / "released" / mode / f"{task}-{i}.json"
            if not path.exists():
                continue
            r = json.loads(path.read_text())
            assert (r["task"], r["case"], r["offset_mode"]) == (task, i, mode)
            assert r["simulation"] == "physical" and r["visual"] == "ta-rgb-v1"
            assert r["sim_commit"] == "256cc90f64cde6bc86ef34b2b0f1ac2162949dc4"
            assert r["sha256"] == "5b5f2977cbd7b2feb2c7709456a8e95cd2d29b03a95b25bb25786643b27b8ae0"
            assert r["round"] == 82 and r["mode"] == "released"
            assert r["jaw"] == "CalibratedGripper" and r["arm_rate_limit"] is None
            assert not r["correction"] and r["episode_seed"] == 9000000 and r["switch_seed"] == 42
            expected = [right] if task != "sort" else [left, right]
            np.testing.assert_allclose(r["wrapper_offsets"], expected if mode == "B" else np.zeros_like(expected), atol=1e-6)
            with np.load(path.with_suffix(".npz")) as data:
                q, gap = data["q"][0], data["gap_mm"][0]
                initial = (q, gap, r["drive_offsets"], r["jaw_limits"], r["limit"])
                if start is not None:
                    for a, b in zip(start, initial):
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
                start = initial
                members = np.random.default_rng([42, 9000000, 713]).integers(3, size=(r["steps"]+4)//5)
                np.testing.assert_array_equal(members, data["members"])
                jaw = data["action"][:, 5::6]
                targets = data["action"].reshape(r["steps"], -1, 6)
                change = np.diff(targets, axis=0, prepend=q.reshape(1, -1, 6))
                arm_delta = np.abs(change[:, :, :5])
                above_legacy = (arm_delta > np.array([3, 4, 4, 3, 3]) + 1e-4).any(axis=(1, 2))
                previous = np.vstack([q[5::6], jaw[:-1]])
                lo, hi = np.array(r["jaw_limits"]).T
                delta = .1 * (hi - lo)
                target = np.where(data["bits"], np.maximum(lo + delta, previous - delta),
                                  np.minimum(lo + .48 * (hi - lo), previous + delta))
                np.testing.assert_allclose(jaw, target, atol=1e-5, rtol=0)
                traces.append((jaw.size, abs(jaw-target).max()))
            row[label] = r["reason"]
            row[label+"_steps"] = r["steps"]
            row[label+"_steps_above_old_arm_limits"] = int(above_legacy.sum())
            row[label+"_max_arm_step_deg"] = round(float(arm_delta.max()), 3)
            for color in ("red", "green"):
                if color == "red" or task == "sort":
                    row[label+"_"+color+"_grasped"] = int(bool(r["grasp_ticks"][color]))
                if task == "sort":
                    row[label+"_"+color+"_placed"] = int(r["placed"][color])
        if "unwrapped" in row and "fixed_offsets" in row:
            rows.append(row)
            print(task, i, row["unwrapped"], row["fixed_offsets"])
    for label in ("unwrapped", "fixed_offsets"):
        group = [r for r in rows if r["task"] == task]
        print(task, label, sum(r[label] == "success" for r in group), "/", len(group),
              "red grasps", sum(r[label+"_red_grasped"] for r in group),
              "green grasps" if task == "sort" else "", sum(r[label+"_green_grasped"] for r in group) if task == "sort" else "")
print(len(traces), "trials checked", sum(n for n, _ in traces), "jaw targets", max(err for _, err in traces))
if len(rows) == 11:
    target = here.parents[2] / "outputs" / "DAgger-round82-offsets.csv"
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    print(target)
