"""Estimate camera corrections strictly from fitting episodes, without changing arm or cube poses."""

import json
from collections import defaultdict

import cv2
import numpy as np

from scripts.policy_camera_samples import OFFSETS, OUT
from scripts.reconstruct_station import ROOT
from scripts.report_walkthroughs import metric_key, rows, xy
from so101.config import compose_run
from so101.simulator.setup import station_from
from so101.simulator.ta_placement import table_points


def baseline(profile):
    return rows(ROOT / "runs/walkthroughs" / profile / "camera-replay/metrics.csv")


def top_estimates(profile, metrics):
    offsets = defaultdict(list)
    for row in metrics:
        task, ep, t, view = metric_key(row)
        if t != 0 or view != "front" or ep % 5 == 3:
            continue
        session = "single" if task != "sort" else ("sort_A" if ep < 49 else "sort_B")
        for color in ("red", "green"):
            pair = np.array([xy(row, color, s) for s in ("sim", "real")])
            if np.isfinite(pair).all():
                offsets[session].append(pair)
    poses = {}
    for session, pairs in offsets.items():
        setup = compose_run(
            "sort_env",
            [
                f"setup={profile}",
                f"setup.front_view={session}",
                "top_alignment@setup=archive",
            ],
        ).setup
        delta = table_points(pairs, station_from(setup), 0.015, rendered=True).reshape(
            -1, 2, 2
        )
        dx, dy = np.median(delta[:, 0] - delta[:, 1], axis=0)
        poses[session] = {
            "near": round(float(setup.cameras.front_from_near_m + dx), 7),
            "left": round(float(setup.cameras.front_from_left_m - dy), 7),
        }
    return poses


def wrist_shift(side, profile, metrics):
    # A single aim correction per physical side. Weight the measured-joint
    # approach, dynamic approach and dynamic closure equally per episode.
    events = {
        int(r["episode"]): int(r["jaw_start"])
        for r in rows(ROOT / "experiments/records/ta-jaw-events.csv")
        if r["task"] == "sort" and r["side"] == side and r["jaw_start"]
    }
    color = "green" if side == "left" else "red"
    differences = []
    for ep in events:
        if ep % 5 == 3:
            continue
        with np.load(OUT / f"{profile}-{ep:03d}.npz") as samples:
            pre = []
            for dt in OFFSETS:
                key = f"{side}_{dt}"
                if dt <= -8 and key + "_sim" in samples:
                    d = samples[key + "_real"][:2] - samples[key + "_sim"][:2]
                    if np.isfinite(d).all():
                        pre.append(d)
            if pre:
                differences.append(np.median(pre, axis=0))
    for row in metrics:
        task, ep, t, view = metric_key(row)
        if (
            task != "sort"
            or view != side + "_wrist"
            or ep % 5 == 3
            or ep not in events
            or t - events[ep] not in (-18, 2)
        ):
            continue
        d = xy(row, color, "real") - xy(row, color, "sim")
        if np.isfinite(d).all():
            differences.append(d)
    return np.median(differences, axis=0)


def aim(wrist, delta):
    # For a fixed world point a rotation of the camera acts inversely.
    x, y = delta / wrist.wrist_focal_px
    current = cv2.Rodrigues(np.deg2rad(wrist.wrist_delta_optical_rotvec_deg))[0]
    change = cv2.Rodrigues(np.array([y, -x, 0.0]))[0]
    return np.rad2deg(cv2.Rodrigues(current @ change)[0].ravel()).round(6).tolist()


def fit(profile):
    metrics = baseline(profile)
    setup = compose_run("sort_env", [f"setup={profile}"]).setup
    shifts = {side: wrist_shift(side, profile, metrics) for side in ("left", "right")}
    print(shifts)
    return {
        "front_poses": top_estimates(profile, metrics),
        "arm": {
            "ta": {
                side: {"wrist_delta_optical_rotvec_deg": aim(setup.arm.ta[side], delta)}
                for side, delta in shifts.items()
            }
        },
    }


if __name__ == "__main__":
    (OUT / "fit.json").write_text(json.dumps(fit("station_8490"), indent=2) + "\n")
