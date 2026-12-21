"""Generate offline evidence, paired timelines, aggregate statistics and provenance."""

import functools
import hashlib
import json
import operator
from collections import defaultdict

import numpy as np

from .audit import file, robust, stats
from .common import OUT, ROOT, TICKS, split


def load(name):
    return json.loads((OUT / (name + ".json")).read_text())


def group(values):
    out = {}
    for k, v in values.items():
        a = np.array(v, float)
        valid = np.isfinite(a).all(1)
        out[k] = {
            "total": len(a),
            "paired": int(valid.sum()),
            "errors": stats(a[valid]),
        }
    return out


def render_metrics():
    data = defaultdict(list)
    samples = functools.reduce(
        operator.iadd,
        [json.loads(f.read_text()) for f in sorted((OUT / "renders").glob("*.json"))],
        [],
    )
    assert len(samples) == 560
    for a in samples:
        key = a["task"] + "/" + a["view"]
        data[key].append([a["errors"][1], a["paired"]])
        if a["task"] == "sort" and a["view"] == "left_wrist" and a["episode"] != 8:
            data[key + "/without_8"].append(data[key][-1])
        if a["task"] == "sort":
            data[key + ("/early" if a["episode"] < 49 else "/late")].append(
                data[key][-1]
            )
    return samples, group(data)


def response(a, q):
    # Frame-rate lag diagnostic, with a fixed common interior for each shift.
    y = a[::8, :5]
    dy = np.diff(y, axis=0)
    dx = np.diff(q[:, :5], axis=0)
    ix = np.arange(3, len(dx) - 3)
    ix = ix[abs(dx[ix]).max(1) > 0.003]
    if not len(ix):
        return []
    lag = min(range(-3, 4), key=lambda l: np.mean((dx[ix] - dy[ix + l]) ** 2))
    reversal = dx[ix] * dx[ix - 1] < 0
    return [
        lag,
        np.median(np.linalg.norm(dy[ix] - dx[ix], axis=1)) * 30,
        np.median(np.linalg.norm(np.diff(dy - dx, axis=0)[ix - 1], axis=1)) * 900,
        float(np.max(np.where(reversal, abs(y[ix] - q[ix, :5]), 0))) * 180 / np.pi,
    ]


def main():
    robust()
    samples, visual = render_metrics()
    report = load("audit")
    report.update(
        render=visual,
        reconstruction=load("reconstruction-paired"),
        control=load("reconstruction"),
        sensitivity=load("sensitivity"),
        camera=load("camera"),
    )
    data = defaultdict(list)
    motion = defaultdict(list)
    traces = []
    inputs = []
    for e in range(100):
        page = {"e": e, "split": split(e)}
        with np.load(TICKS / f"sort-{e}-3b-action.npz") as f:
            proxy = f["arm"][::8]
        with np.load(OUT / f"recon-paired/sort-{e}.npz") as f:
            for j, (s, role) in enumerate([("left", "green"), ("right", "red")]):
                page[s] = {
                    "grade": f[role][:, 7].astype(int).tolist(),
                    "occ": f[role + str(j + 1)].tolist(),
                    "proxy": np.rad2deg(proxy[:, j, :6]).round(2).tolist(),
                }
        for k, b in [("3b", "B0"), ("B2", "B2")]:
            hit = np.load(OUT / f"contact-{e}-{b}.npz")["log"]
            graph = load(f"sort-{e}-{k}")
            with np.load(file("sort", e, k)) as f:
                q = f["path"]
                arm = f["arm"]
                m = json.loads(str(f["meta"]))
                inputs.append([e, k, m["config"], m["input_hash"]])
            page[k] = m["terminal"]
            for j, s in enumerate(m["sides"]):
                p = q[:, j, :5]
                rec = np.repeat(
                    np.max(abs(np.gradient(p, axis=0)), 1) < np.deg2rad(1) / 30, 8
                )[: len(hit)]
                loaded = hit[:, j, 0] > 0.0001
                mask = hit[:, j, 2] > 0.0001
                err = np.array(graph[s]["error"])
                data[s + "/" + k].append(
                    [
                        len(rec),
                        rec.sum(),
                        (rec & loaded).sum(),
                        loaded.sum(),
                        mask.sum(),
                        (hit[:, j, 3] < -0.002).sum(),
                    ]
                )
                motion[s + "/" + k + "/stationary_impulse_Ns"].extend(
                    hit[rec & loaded, j, 0]
                )
                for name, subset in [("loaded", loaded), ("clear", ~loaded)]:
                    motion[s + "/" + k + "/" + name].extend(err[(rec & subset)[::8]])
                r = response(arm[:, j], q[:, j])
                if r:
                    motion[s + "/" + k + "/response"].append(r)
                graph[s]["self"] = (
                    np.r_[False, loaded[1:].reshape(-1, 8).any(1)].astype(int).tolist()
                )
                graph[s]["table"] = (
                    np.r_[False, mask[1:].reshape(-1, 8).any(1)].astype(int).tolist()
                )
                page[s][k] = graph[s]
        traces.append(page)
    report["contact"] = {
        k: {
            "ticks": np.sum(v, 0).tolist(),
            "episodes": (np.array(v) > 0).sum(0).tolist(),
        }
        for k, v in data.items()
    }
    for mode in ["free", "gravity", "workspace"]:
        for source in [0, 1]:
            arr = np.vstack(
                [
                    np.load(OUT / f"matched-{i}-{mode}.npz")[str(source)]
                    for i in [1, 6, 51, 56]
                ]
            )
            valid = arr[:, -2] == 0
            k = mode + ("/left" if source == 0 else "/right")
            report.setdefault("no_loaded_contacts", {})[k] = {
                "n": int(valid.sum()),
                "difference_mm": stats(
                    np.linalg.norm(arr[valid, :3] - arr[valid, 9:12], axis=1)
                ),
            }
    report["motion"] = {k: stats(v) for k, v in motion.items()}
    report["placement"] = {
        k: stats([row[2:] for row in v if row[0] % 5 == 3])
        for k, v in load("placement").items()
    }
    report["sha256"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [
            *(ROOT / "configs/paired_arm").glob("*.yaml"),
            OUT / "grid.json",
            TICKS.parent / "provenance.json",
        ]
    }
    report["sort_inputs"] = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    from .gates import checks, independent_tests, isolation

    report["kinematic_controls"] = independent_tests()
    report["isolation"] = isolation()
    report["actions"] = load("actions")
    report["gates"] = checks(report)
    report["adopt"] = all(
        value is True
        for checks_ in report["gates"].values()
        for value in checks_.values()
    )
    dest = ROOT / "experiments/records/paired-arm.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    html = (ROOT / "scripts/paired_arm/view.html").read_text()
    (OUT / "index.html").write_text(
        html.replace(
            "/*DATA*/", json.dumps(traces, separators=(",", ":"), allow_nan=False)
        ).replace("/*RENDERS*/", json.dumps(samples))
    )
    print(report["contact"], report["motion"])


if __name__ == "__main__":
    main()
