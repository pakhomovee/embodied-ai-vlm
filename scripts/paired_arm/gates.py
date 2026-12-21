"""Reproducible, fail-closed adoption checks for the experimental replay."""

import numpy as np

from scripts.phase4.reconstruct import fk

from .audit import file, stats
from .camera import evaluate, specs, start, w
from .common import OUT, base


def independent_tests():
    result = {}
    for s in ["left", "right"]:
        data = w.load("sort", s)
        tests = {}
        for k in ["B0", "B1", "B3"]:
            x = start("sort", s)
            x[:5] += specs()[k]["zeros"]["sort-" + s]
            tests[k] = evaluate(data, x, np.zeros(2), 1)
        result[s] = tests
    return result


def isolation():
    out = {}
    for j, s in enumerate(["left", "right"]):
        v = {k: [] for k in ["free", "gravity", "workspace", "B2", "proxy"]}
        for e in [1, 6, 51, 56]:
            with np.load(file("sort", e, "B2")) as f:
                p = f["path"][1:, j, :5]
                q = f["arm"][8::8, j, :5]
            with np.load(file("sort", e, "3b", "action")) as f:
                proxy = f["arm"][8::8, j, :5]

            def pos(x, s=s):
                m = base("sort", s)
                return fk(np.rad2deg(x) - m["joint_delta_deg"], s, m)[0]

            for k, series in v.items():
                a = (
                    q
                    if k == "B2"
                    else proxy
                    if k == "proxy"
                    else np.load(OUT / f"matched-{e}-{k}.npz")["2"][
                        7::8, j * 9 + 3 : j * 9 + 8
                    ]
                )
                series.extend(np.linalg.norm(pos(a) - pos(p), axis=1))
        out[s] = {k: stats(x) for k, x in v.items()}
    return out


def checks(r):
    t = r["tracking"]
    c = r["camera"]["sort-left"]["C3"]["test"]
    im = r["render"]
    a = im["sort/left_wrist"]["errors"]
    st = t["sort/left/B2/test/stationary"]
    approach = t["sort/left/B2/test/approach"]
    arm = {
        "engineering_travel": max(
            max(v) for k, v in r["limits"].items() if k.endswith("B2")
        )
        < 0.001,
        "free": r["matched"]["free"][0] <= 0.25 and r["matched"]["free"][1] <= 0.5,
        "stationary": st[0][0] <= 2 and st[1][0] <= 4 and st[0][2] <= 0.5,
        "approach": approach[0][0] <= 2.75 and approach[1][0] <= 5,
        "closure": t["sort/left/B2/test/closure"][0][0] <= 3.5,
        "lift": t["sort/left/B2/test/lift"][0][0] <= 4.5,
        "parity": all(
            abs(
                t[f"sort/left/B2/test/{p}"][0][0] / t[f"sort/right/B2/test/{p}"][0][0]
                - 1
            )
            <= 0.15
            for p in ["approach", "closure", "lift"]
        ),
        "right_tracking": all(
            t[f"{task}/right/B2/test/{p}"][i][0]
            <= 1.05 * t[f"{task}/right/3b/test/{p}"][i][0]
            for task in ["lift", "stack", "sort"]
            for p in ["all", "stationary", "approach", "closure", "lift"]
            for i in [0, 1]
        ),
    }
    camera = {
        "left_center": a[0][1] <= 20 and a[1][1] <= 50,
        "left_outline": c["outline"][0] <= 13,
        "left_board": c["board"][0] <= 6,
        "left_finger": c["finger"][0] <= 5,
        "right_center": im["sort/right_wrist"]["errors"][0][1] <= 13,
        "right_finger": r["camera"]["sort-right"]["C2"]["test"]["finger"][0] <= 5,
        "right_images": all(
            z[1] <= z[0] * 1.05
            for k in ["lift/wrist", "stack/wrist", "sort/right_wrist"]
            for z in im[k]["errors"][:2]
        ),
        "session_gain": all(
            im["sort/left_wrist/" + p]["errors"][i][1]
            < im["sort/left_wrist/" + p]["errors"][i][0]
            for i in [0, 1]
            for p in ["early", "late"]
        ),
    }
    gates = {"arm": arm, "camera": camera}
    for task, minimum, cap in [("lift", 50, 0), ("stack", 82, 4), ("sort", 76, 6)]:
        row = r["tasks"][task]
        gates[task] = {
            "score": row["after"] >= minimum,
            "reserved": sum(i % 5 == 3 for i in row["lost"]) <= 1,
            "flags": not row["new_flags"],
            "sensitivity": len(r["sensitivity"].get(task + "-B2", {})) <= cap,
        }
    for k, row in r["reconstruction"].items():
        if k == "synthetic":
            gates[k] = {
                m: x["position_mm"][0] <= 1 and x["position_mm"][1] <= 3
                for m, x in row.items()
            }
        else:
            gates[k] = {
                "coverage": row["covered"][1] >= 0.8 * row["visible"],
                "front": row["front"][1] <= 3 and row["front"][2] <= 7,
                "wrist": row["wrist"][1] <= (25 if "left" in k else 12),
            }
    gates["unverified"] = {
        "independent_event_timing": None,
        "physical_action_mapping": None,
        "actual_mechanical_stops": None,
        "real_clearance": None,
    }
    return gates
