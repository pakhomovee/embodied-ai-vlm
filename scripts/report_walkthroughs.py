"""Generate the evidence scorecard from the frozen fits, station audits and translation grids."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import replay_ta_fixed as replay


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def stats(values):
    clean = np.array([v for v in values if np.isfinite(v)])
    if not len(clean):
        return {"n": 0, "median": None, "p90": None}
    return {
        "n": len(clean),
        "median": float(np.median(clean)),
        "p90": float(np.percentile(clean, 90)),
    }


def metric_key(row):
    return row["task"], int(row["episode"]), int(row["frame"]), row["camera"]


def xy(row, color, source):
    return np.array([float(row[f"{color}_{source}_{k}"]) for k in ("u", "v")])


def wrist_comparison(metrics, baseline, jaw):
    output = {}
    for session in ("A", "B"):
        for phase in ("all", "pickup"):
            matches = []
            for row in metrics:
                task, i, t, cam = metric_key(row)
                if (
                    cam != "left_wrist"
                    or row["split"] != "reserved"
                    or (i < 49) != (session == "A")
                ):
                    continue
                onset = jaw.get((task, i, "green"))
                if phase == "pickup" and (not onset or t != int(onset) + 2):
                    continue
                matches.append(row)
            result = {}
            for name in ("baseline", "station"):
                differences = []
                disagreement = 0
                for row in matches:
                    old = baseline[metric_key(row)]
                    real = xy(row, "green", "real")
                    prediction = xy(row if name == "station" else old, "green", "sim")
                    disagreement += int(
                        np.isfinite(real).all() != np.isfinite(prediction).all()
                    )
                    if (
                        np.isfinite(xy(old, "green", "sim")).all()
                        and np.isfinite(xy(row, "green", "sim")).all()
                    ):
                        differences.append(np.linalg.norm(real - prediction))
                result[name] = dict(
                    **stats(differences),
                    visibility_misses=disagreement,
                    total=len(matches),
                )
            output[f"{session}_{phase}"] = result
    return output


def optical_trial(metrics):
    """Fit bounded principal point, focal scale, roll and radial term on paired detections."""
    report = {}
    for group in ("A", "B"):
        samples = [
            r
            for r in metrics
            if r["camera"] == "left_wrist"
            and (int(r["episode"]) < 49) == (group == "A")
        ]

        def design(row):
            x, y = xy(row, "green", "sim") - [320, 240]
            radius = (x * x + y * y) / (400**2)
            return np.array([[1, 0, x, -y, radius * x], [0, 1, y, x, radius * y]])

        fit = [
            r
            for r in samples
            if r["split"] == "fit"
            and all(np.isfinite(xy(r, "green", s)).all() for s in ("sim", "real"))
        ]
        if len(fit) < 5:
            report[group] = {
                "fit_pairs": len(fit),
                "unresolved": "Insufficient paired detections",
            }
            continue
        A = np.stack([design(r) for r in fit])
        b = np.stack([xy(r, "green", "real") - xy(r, "green", "sim") for r in fit])
        params = np.zeros(5)
        limits = np.array([12, 12, 0.08, 0.02, 0.12])
        for _ in range(10):
            residual = (A @ params) - b
            w = (
                np.minimum(1, 25 / np.maximum(np.linalg.norm(residual, axis=1), 1))
                ** 0.5
            )
            lhs = (A * w[:, None, None]).reshape(-1, 5)
            rhs = (b * w[:, None]).ravel()
            # Prior equivalent to two 10-pixel anchor observations at each search bound.
            params = np.linalg.lstsq(
                np.vstack((lhs, np.diag(14 / limits))),
                np.r_[rhs, np.zeros(5)],
                rcond=None,
            )[0].clip(-limits, limits)
        before, after = [], []
        for r in samples:
            if r["split"] == "reserved":
                offset = xy(r, "green", "real") - xy(r, "green", "sim")
                before.append(np.linalg.norm(offset))
                after.append(np.linalg.norm(offset - design(r) @ params))
        report[group] = {
            "params": params.tolist(),
            "baseline": stats(before),
            "candidate": stats(after),
            "fit_pairs": len(fit),
        }
    return report


def grid_results(path):
    cells = [r for f in path.glob("sort-*.csv") for r in rows(f)]
    if not cells:
        return {"complete": False, "trials": 0}
    keys = {(int(r["episode"]), float(r["dx_mm"]), float(r["dy_mm"])) for r in cells}
    if len(keys) != len(cells):
        raise ValueError("Duplicate perturbation trial")
    radii = {}
    for radius in (0, 0.5, 1, 2):
        subset = [r for r in cells if float(r["radius_mm"]) == radius]
        groups = {}
        for r in subset:
            groups.setdefault(r["episode"], []).append(int(r["success"]))
        radii[str(radius)] = {
            "trials": len(subset),
            "successes": sum(map(sum, groups.values())),
            "passed_every_direction": sum(all(v) for v in groups.values()),
        }
    return {
        "complete": len(cells) == 1300,
        "trials": len(cells),
        "nominal_green_peak_mm": {
            r["episode"]: float(r["peak_mm"])
            for r in cells
            if r["episode"] in ("23", "28") and float(r["radius_mm"]) == 0
        },
        "radii": radii,
        "passed_entire_grid": sum(
            all(int(r["success"]) for r in cells if int(r["episode"]) == i)
            for i in {int(r["episode"]) for r in cells}
        ),
    }


def report(station, root, baseline, labels, jaw):
    folder = root / station
    read = lambda name: json.loads((folder / name).read_text())
    metrics = rows(folder / "audit/metrics.csv")
    outcomes = rows(folder / "audit/outcomes.csv")
    if set(map(metric_key, metrics)) != baseline.keys():
        raise ValueError("Camera comparison requires identical frame keys")
    reg = read("registration.json")
    tape = rows(folder / "tape.csv")
    compared = [r for r in tape if r["center_error_px"]]
    cube_rows = rows(folder / "cube-materials.csv")
    if len(cube_rows) != 90 or len(tape) != 600:
        raise ValueError(f"{station} material audit is incomplete")
    cube_materials = {}
    for color in ("red", "green"):
        group = [r for r in cube_rows if r["color"] == color]
        eligible = [r for r in group if r["area_ratio"]]
        cube_materials[color] = {
            "total": len(group),
            "paired_usable": len(eligible),
            "area_ratio": stats([float(r["area_ratio"]) for r in eligible]),
            "region_median_channel_difference": [
                stats([float(r[f"{ch}_difference"]) for r in eligible])["median"]
                for ch in ("red", "green", "blue")
            ],
        }
    streams = {}
    for task, view in sorted({(r["task"], r["camera"]) for r in metrics}):
        rr = [
            r
            for r in metrics
            if (r["task"], r["camera"]) == (task, view) and r["split"] == "reserved"
        ]
        color = "green" if view == "left_wrist" else "red"
        rr0 = [baseline[metric_key(r)] for r in rr]
        common = [
            (a, b)
            for a, b in zip(rr0, rr)
            if all(float(x[f"{color}_sim_area"]) > 0 for x in (a, b))
        ]
        streams[f"{task}/{view}"] = {
            "frames": len(rr),
            "mae80": float(np.mean([float(r["mae80"]) for r in rr])),
            "baseline_mae80": float(np.mean([float(r["mae80"]) for r in rr0])),
            "sharpness_ratio": float(
                np.median([float(r["sharp_sim"]) for r in rr])
                / np.median([float(r["sharp_real"]) for r in rr])
            ),
            "target_pixel_error": stats(
                [
                    np.linalg.norm(xy(r, color, "sim") - xy(r, color, "real"))
                    for _, r in common
                ]
            ),
            "baseline_target_pixel_error": stats(
                [
                    np.linalg.norm(xy(r, color, "sim") - xy(r, color, "real"))
                    for r, _ in common
                ]
            ),
            "detected_area_ratio": stats(
                [
                    float(r[f"{color}_sim_area"]) / float(r[f"{color}_real_area"])
                    for r in rr
                    if float(r[f"{color}_real_area"]) > 0
                ]
            ),
        }
        if view == "left_wrist":
            for label, records in (("station", rr), ("parent", rr0)):
                distances = []
                for sample in records:
                    if int(sample["frame"]) != 0:
                        continue
                    for y in (390, 410, 430, 450):
                        a, b = sample[f"real_edge{y}"], sample[f"sim_edge{y}"]
                        if a and b:
                            distances.append(abs(float(a) - float(b)))
                streams[f"{task}/{view}"][label + "_reset_jaw_edge_px"] = stats(
                    distances
                )
    timing = {}
    for r in rows(folder / "audit/contacts.csv"):
        task, i, color = r["task"], int(r["episode"]), r["cube"]
        ref = jaw.get((task, i, color))
        if not ref or not ref["jaw_start"]:
            continue
        key = f"{task}/{color}"
        entry = timing.setdefault(
            key,
            {
                "onsets": 0,
                "onsets_within_three": 0,
                "releases": 0,
                "releases_within_three": 0,
            },
        )
        entry["onsets"] += 1
        entry["onsets_within_three"] += int(
            bool(r["grip_start"])
            and abs(int(r["grip_start"]) - int(ref["jaw_start"])) <= 3
        )
        if ref["end_censored"] == "0":
            entry["releases"] += 1
            entry["releases_within_three"] += int(
                bool(r["grip_end"])
                and abs(int(r["grip_end"]) - int(ref["last_plateau_sample"])) <= 3
            )
    visual = Counter()
    for r in outcomes:
        visual[(labels[r["task"], int(r["episode"])], bool(int(r["passed"])))] += 1
    with (folder / "paired-verdicts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "task",
                "episode",
                "visual_label",
                "parent",
                "station",
                "change",
            ],
        )
        writer.writeheader()
        for row in outcomes:
            old, new = int(row["expected"]), int(row["passed"])
            writer.writerow(
                {
                    "task": row["task"],
                    "episode": row["episode"],
                    "visual_label": labels[row["task"], int(row["episode"])],
                    "parent": old,
                    "station": new,
                    "change": (
                        "gain" if new > old else "loss" if old > new else "same"
                    ),
                }
            )
    return {
        "station": station,
        "registered": reg["registered_fit_views"],
        "fit_frames": len(list((folder / "fit").glob("*.jpg"))),
        "geometry": reg["landmarks"],
        "board_edge_mm": reg["board_edge_check_mm"],
        "coverage": read("surface-coverage.json"),
        "mesh": read("dense-registration.json"),
        "tape": {
            "total": len(tape),
            "matched": len(compared),
            "by_rail": {
                g: stats(
                    [
                        float(r["center_error_px"])
                        for r in compared
                        if r["category"] == g
                    ]
                )
                for g in ("interior", "outer")
            },
            "width_px": stats([float(r["width_error_px"]) for r in compared]),
            "region_median_channel_difference": {
                g: [
                    float(
                        np.median([float(r[f"{g}_{c}_difference"]) for r in compared])
                    )
                    for c in "rgb"
                ]
                for g in ("tape", "table")
            },
        },
        "cube_materials": cube_materials,
        "camera_streams": streams,
        "left_wrist": wrist_comparison(
            metrics, baseline, {k: v["jaw_start"] for k, v in jaw.items()}
        ),
        "camera_candidate": optical_trial(metrics),
        "replay_episodes": len(outcomes),
        "paired_images": len(metrics),
        "replay_passes": {
            k: sum(int(r["passed"]) for r in outcomes if r["task"] == k)
            for k in replay.ENVS
        },
        "changed_outcomes": [r for r in outcomes if r["passed"] != r["expected"]],
        "jaw_proxy": timing,
        "visual_labels": {
            k: {"pass": visual[k, True], "miss": visual[k, False]} for k, _ in visual
        },
        "grid": grid_results(root / "grid" / station),
    }


def assessment(result):
    limits = {"median_px": 5.4, "p90_px": 14.4}
    geometry = all(
        group[name] <= value
        for group in result["geometry"].values()
        for name, value in limits.items()
    )
    tape = result["tape"]
    color = all(
        abs(ch) <= 10
        for channels in tape["region_median_channel_difference"].values()
        for ch in channels
    )
    wrist = result["left_wrist"]
    wrist_gain = all(
        v["station"]["median"] is not None
        and v["station"]["median"] <= 0.9 * v["baseline"]["median"]
        and v["station"]["p90"] <= v["baseline"]["p90"]
        and v["station"]["visibility_misses"]
        <= v["baseline"]["visibility_misses"] + 0.01 * v["station"]["total"]
        for v in wrist.values()
    )
    grid = result["grid"]
    return {
        "held_out_geometry": {"passed": geometry, "limits_px": limits},
        "table_and_tape_color": {"passed": color, "max_channel_median_difference": 10},
        "native_tape_geometry": {
            "passed": all(
                tape["by_rail"][name]["median"] is not None
                and tape["by_rail"][name]["median"] < limit
                for name, limit in (("interior", 2), ("outer", 3))
            )
            and tape["width_px"]["median"] is not None
            and tape["width_px"]["median"] < 2,
            "limits_px": {"interior_center": 2, "outer_center": 3, "width": 2},
        },
        "reset_cube_materials": {
            "passed": all(
                c["area_ratio"]["median"] is not None
                and 0.9 <= c["area_ratio"]["median"] <= 1.1
                and all(
                    ch is not None and abs(ch) <= 10
                    for ch in c["region_median_channel_difference"]
                )
                for c in result["cube_materials"].values()
            ),
            "area_ratio_limits": [0.9, 1.1],
            "max_channel_median_difference": 10,
        },
        "wrist_edge_strength": {
            "passed": all(
                0.8 <= v["sharpness_ratio"] <= 1.2
                for k, v in result["camera_streams"].items()
                if "wrist" in k
            ),
            "ratio_limits": [0.8, 1.2],
        },
        "wrist_pickup_and_full_session_proxy": {
            "passed": wrist_gain,
            "required_median_reduction": 0.10,
        },
        "physical_transfer": {
            "sort_23_green_cleared_5mm": grid.get("nominal_green_peak_mm", {}).get(
                "23", 0
            )
            > 5,
            "sort_28_green_cleared_5mm": grid.get("nominal_green_peak_mm", {}).get(
                "28", 0
            )
            > 5,
            "status": "Uncertified; inspect transport intervals and trajectory error.",
        },
        "archive_regression": {
            "passed": not result["changed_outcomes"]
            and result["replay_episodes"] == 250
        },
        "perturbation_grid": {
            "passed": grid["complete"]
            and grid["passed_entire_grid"] >= 67
            and all(
                grid["radii"][str(r)]["passed_every_direction"] >= n
                for r, n in ((0.5, 75), (1, 73), (2, 70))
            )
        },
        "unresolved": [
            "absolute scale independently measured at each station",
            "exact physical station to archive session mapping",
            "all printed faces and PCB text in omitted views",
            "per-link reflectance and removal of every baked shadow in dense geometry",
            "95 percent of independently observed physical grasp and release times",
            "true metric object trajectory during occluded carry",
            "test-lighting and closed-loop hardware transfer",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        required=True,
        type=Path,
        help="ta_contact camera verification CSV",
    )
    args = parser.parse_args()
    root = replay.ROOT / "runs/walkthroughs"
    baseline = {metric_key(r): r for r in rows(args.baseline)}
    labels = {
        (r["task"], int(r["episode"])): r["visual_outcome"]
        for r in rows(replay.FIXTURES.with_name("ta-visual-labels.csv"))
    }
    jaw = {
        (r["task"], int(r["episode"]), r["object_color"]): r
        for r in rows(replay.FIXTURES.with_name("ta-jaw-events.csv"))
    }
    output = {s: report(s, root, baseline, labels, jaw) for s in replay.WALKTHROUGHS}
    for result in output.values():
        result["acceptance"] = assessment(result)
    (root / "scorecard.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
