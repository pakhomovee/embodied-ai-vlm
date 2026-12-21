"""Offline recovery of moving checker positions and frame timing from the December TA log."""

import argparse
import csv
import functools
import hashlib
import json
import operator
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from console.mt06_b import calibrate as c

OUT = Path("runs/diagnostic/session")
DIGEST = "b7d3403e427ffd4706d0cbe2775f24b2a79a2990c67d6488426dde17f62eb54f"


def image(z, folder, view):
    return cv2.imdecode(
        np.frombuffer(z.read(folder + "/" + view + ".png"), np.uint8), cv2.IMREAD_COLOR
    )


def tape_registration(ref, im):
    # Register actual strips, without assuming straightness or orthogonality.
    mask = np.zeros(ref.shape[:2], np.uint8)
    mask[119:365, 280:580] = 255
    gray = [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in (ref, im)]
    corr, warp = cv2.findTransformECC(
        *gray,
        np.eye(2, 3, dtype=np.float32),
        cv2.MOTION_EUCLIDEAN,
        (3, 60, 1e-6),
        mask,
        5,
    )
    if corr < 0.9:
        raise ValueError("Unreliable tape reference")
    return corr, warp


def locate(im, pose, warp):
    aligned = cv2.warpAffine(
        im, warp, (640, 480), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    gray = c.checker_image(aligned[:, :, ::-1].copy(), pose, "right")
    for flags in [0, cv2.CALIB_CB_ACCURACY, cv2.CALIB_CB_EXHAUSTIVE]:
        ok, pts = cv2.findChessboardCornersSB(gray, (6, 9), flags=flags)
        if ok:
            break
    if not ok:
        raise ValueError("No complete board")
    pts = pts.reshape(9, 6, 2)
    if pts[0, 0, 1] > pts[-1, 0, 1]:
        pts = pts[::-1]
    if pts[0, 0, 0] > pts[0, -1, 0]:
        pts = pts[:, ::-1]
    c.check_far_edge(gray, pts)
    xy = (pts.reshape(-1, 2)[:, ::-1] - [330, 300]) / 2 + c.checker_center("right")
    local = c.checker_xy(21.12, "right") - c.checker_center("right")
    M, _ = cv2.estimateAffinePartial2D(local, xy, ransacReprojThreshold=1.5)
    R = M[:, :2] / np.linalg.norm(M[:, 0])
    offset = np.median(xy - local @ R.T, axis=0)
    residual = np.linalg.norm(xy - local @ R.T - offset, axis=1)
    if (residual < 1.5).sum() < 45 or np.linalg.det(R) < 0:
        raise ValueError("Inconsistent measured grid")
    quality = {
        "side": "right",
        "square_mm": 21.12,
        "board_center_mm": offset.tolist(),
        "board_rotation": R.tolist(),
    }
    return quality, residual


def project(xy, pose, warp):
    return c.project(np.c_[xy, np.zeros(len(xy))], pose) @ warp[:, :2].T + warp[:, 2]


def boards(z):
    rows = list(csv.DictReader(z.read("captures.csv").decode().splitlines()))
    d = rows[10]["folder"]
    meta = json.loads(z.read(d + "/calibration.json"))
    pose = np.r_[
        meta["camera_center_mm"],
        cv2.Rodrigues(np.array(meta["world_to_cv_rotation"]).T @ c.CV_FROM_SIM)[
            0
        ].ravel(),
    ]
    ref = image(z, d, "front")
    times = {a["folder"]: a["local_time"][11:19] for a in rows}
    records = []
    samples = {}
    for f in sorted(n for n in z.namelist() if n.endswith("/front.png")):
        folder = f[:-10]
        label = times.get(folder, Path(folder).name)
        im = image(z, folder, "front")
        r = {"capture": label}
        records.append(r)
        try:
            corr, warp = tape_registration(ref, im)
            anchors = np.array([[168, 245], [300, 150], [400, 315], [530, 290]])
            drift = np.linalg.norm(
                anchors @ warp[:, :2].T + warp[:, 2] - anchors, axis=1
            )
            r.update(tape_corr=corr, max_shift_px=float(max(drift)))
            quality, error = locate(im, pose, warp)
        except (ValueError, cv2.error) as e:
            r["reason"] = str(e)[:60]
            continue
        R = np.array(quality["board_rotation"])
        offset = np.array(quality["board_center_mm"])
        yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        r.update(
            center_mm=offset.tolist(),
            yaw_deg=yaw,
            grid_median_mm=float(np.median(error)),
            inliers=int((error < 1.5).sum()),
        )
        grid = project(c.checker_world(quality), pose, warp)
        for u, v in np.rint(grid).astype(int):
            cv2.circle(im, (u, v), 2, (10, 230, 60), -1)
        cv2.putText(
            im,
            f"{label}   X {offset[0]:.1f}   Y {offset[1]:.1f} mm   yaw {yaw:+.1f} deg",
            (10, 452),
            0,
            0.56,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(OUT / (label.replace(":", "") + ".jpg")), im)
        if folder + "/right_wrist.png" not in z.namelist():
            continue
        capture = json.loads(z.read(folder + "/capture.json"))
        q = np.array(capture["state"]["right_arm"])
        wrist = image(z, folder, "right_wrist")
        s = c.wrist_checker(wrist[:, :, ::-1].copy(), q, "sort", "right", quality)
        if s is not None:
            r["corners"] = len(s[1])
            samples[label] = (s, wrist)
    return records, samples


def fit_lens(samples):
    K = np.array([[1200.0, 0, 320], [0, 1200.0, 240], [0, 0, 1.0]])
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
    )
    rms, K, D, *_ = cv2.calibrateCamera(
        [a[1].astype("float32") for a in samples],
        [a[2].astype("float32") for a in samples],
        (640, 480),
        K,
        None,
        flags=flags,
    )
    return {"focal_px": float(K[0, 0]), "k1": float(D[0, 0]), "rms_px": rms}


def rms_by_pose(sample, f, k):
    _, xyz, uv = sample
    K = np.array([[f, 0.0, 320], [0.0, f, 240], [0.0, 0.0, 1.0]])
    D = np.array([k, 0.0, 0.0, 0.0, 0.0])
    ok, rv, t = cv2.solvePnP(xyz, uv, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("Pose failed")
    rv, t = cv2.solvePnPRefineLM(xyz, uv, K, D, rv, t)
    residual = cv2.projectPoints(xyz, rv, t, K, D)[0][:, 0] - uv
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def rigid_mount(samples, lens, prior):
    # Transform each sheet observation into its corresponding gripper frame.
    # This leaves one rigid camera pose common to every arm configuration.
    world = []
    pixels = []
    for q, xyz, uv in samples:
        p, R = c.gripper_pose(q, "right", prior)
        world.append((xyz - p) @ R)
        pixels.append(uv)
    f = lens["focal_px"]
    K = np.array([[f, 0.0, 320], [0.0, f, 240], [0.0, 0.0, 1.0]])
    D = np.array([lens["k1"], 0.0, 0.0, 0.0, 0.0])
    q = samples[0][0]
    origin, base = c.gripper_pose(q, "right", prior)
    center, axes = c.wrist_pose(q, "right", prior)
    rv = cv2.Rodrigues(axes.T @ base)[0]
    tv = (axes.T @ (origin - center)).reshape(3, 1)
    rv, tv = cv2.solvePnPRefineLM(np.vstack(world), np.vstack(pixels), K, D, rv, tv)
    R = cv2.Rodrigues(rv)[0].T
    return {
        "lens_in_gripper_mm": (-R @ tv).ravel().tolist(),
        "optical_axes_in_gripper": R.tolist(),
    }


def rigid_error(s, mount, lens, prior):
    q, xyz, uv = s
    p, R = c.gripper_pose(q, "right", prior)
    rays = ((xyz - p) @ R - mount["lens_in_gripper_mm"]) @ mount[
        "optical_axes_in_gripper"
    ]
    xy = rays[:, :2] / rays[:, 2:]
    px = xy * lens["focal_px"] * (
        1 + lens["k1"] * np.sum(xy**2, axis=1, keepdims=True)
    ) + [320, 240]
    return float(np.median(np.linalg.norm(px - uv, axis=1)))


def audit_lens(samples):
    # Repeats and nearly identical postures must stay in the same fold.
    groups = [["16:36:09", "16:36:45"], ["16:39:58"], ["16:40:23", "16:44:18"]]
    keys = functools.reduce(operator.iadd, groups, [])
    obs = {key: samples[key][0] for key in keys}
    old = json.loads(
        Path("experiments/records/camera-diagnostic/checker.json").read_text()
    )["right"]
    new = c.solve_wrist("sort", "right", [obs[keys[-1]]], old["joint_delta_deg"])
    result = {
        "lens": fit_lens(list(obs.values())),
        "fixed_joints_single_pose": new,
        "by_capture": {},
    }
    result["rigid_candidate"] = rigid_mount(list(obs.values()), result["lens"], old)
    for group in groups:
        lens = fit_lens([s for key, s in obs.items() if key not in group])
        mount = rigid_mount(
            [s for key, s in obs.items() if key not in group], lens, old
        )
        for key in group:
            s = obs[key]

            def median(model, sample):
                return float(
                    np.median(
                        np.linalg.norm(c.wrist_residual(model, "right", sample), axis=1)
                    )
                )

            result["by_capture"][key] = {
                "corners": len(s[1]),
                "held_family_lens": lens,
                "rigid_held_median_px": rigid_error(s, mount, lens, old),
                "rigid_in_sample_px": rigid_error(
                    s, result["rigid_candidate"], result["lens"], old
                ),
                "measured_degrees_pct": s[0].tolist(),
                "world_mm_image_px": np.c_[s[1], s[2]].tolist(),
                "prior_median_px": median(old, s),
                "new_single_pose_median_px": median(new, s),
                "pose_refit_old_rms_px": rms_by_pose(s, old["wrist_focal_px"], 0.0),
                "pose_refit_new_rms_px": rms_by_pose(s, lens["focal_px"], lens["k1"]),
            }
    return result


def percentiles(values):
    return np.percentile(values, [50, 95]).tolist()


def timing(z):
    runs = list(csv.DictReader(z.read("runs.csv").decode().splitlines()))
    commands = list(csv.DictReader(z.read("commands.csv").decode().splitlines()))
    out = {}
    timing_rows = []
    for run in runs:
        log = next(n for n in z.namelist() if n.endswith("/" + run["source"]))
        entries = [json.loads(line) for line in z.read(log).splitlines()]
        batch = [r for r in commands if r["run_id"] == run["run_id"]]
        if len(batch) != int(run["arm_commands"]):
            raise ValueError("Run incomplete")
        for side in sorted({r["arm"] for r in batch}):
            arm = [r for r in batch if r["arm"] == side]
            times = np.array([float(r["measured_unix_s"]) for r in arm])
            sent = np.array([float(r["sent_unix_s"]) for r in arm])
            joint = np.array(
                [
                    [float(r["measured_" + j + "_deg"]) for j in c.JOINTS[:5]]
                    for r in arm
                ]
            )
            starts = []
            for r in arm:
                idx = int(r["command_line"]) - 1
                assert (
                    entries[idx]["event"] == "command_sent"
                    and entries[idx]["arm"] == side
                )
                m = next(
                    j
                    for j in range(idx - 1, -1, -1)
                    if entries[j]["event"] == "measured"
                )
                assert entries[m]["time"] == float(r["measured_unix_s"])
                e = next(
                    entries[j]
                    for j in range(m - 1, -1, -1)
                    if entries[j]["event"] == "camera_age"
                )
                view = (
                    side.split("_")[0] + "_wrist" if run["task"] == "sort" else "wrist"
                )
                starts.append(
                    [e["time"] - e["seconds"][name] for name in ("front", view)]
                )
            starts = np.array(starts)
            key = run["task"] + "_" + side
            data = out.setdefault(
                key,
                {
                    "front_ms": [],
                    "wrist_ms": [],
                    "skew_ms": [],
                    "period_ms": [],
                    "front_repeat": [],
                    "wrist_repeat": [],
                    "joint_motion_deg": [],
                },
            )
            for i, v in enumerate(["front", "wrist"]):
                data[v + "_ms"].extend((times - starts[:, i]) * 1000)
                data[v + "_repeat"].extend(np.abs(np.diff(starts[:, i])) < 0.001)
            data["skew_ms"].extend(abs(starts[:, 0] - starts[:, 1]) * 1000)
            data["period_ms"].extend(np.diff(times) * 1000)
            q = np.stack([np.interp(starts[:, 1], times, v) for v in joint.T], axis=1)
            data["joint_motion_deg"].extend(
                np.max(abs(q - joint), axis=1)[starts[:, 1] >= times[0]]
            )
            for i, r in enumerate(arm):
                timing_rows.append(
                    [
                        run["run_id"],
                        side,
                        r["step"],
                        times[i] - times[0],
                        *(starts[i] - times[0]),
                        sent[i] - times[0],
                    ]
                )
    with (OUT / "timing.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "arm",
                "step",
                "measurement_s",
                "front_arrival_s",
                "wrist_arrival_s",
                "sent_s",
            ]
        )
        writer.writerows(timing_rows)
    return {
        k: {
            "count": len(d["front_ms"]),
            **{
                a: float(np.mean(v)) if a.endswith("repeat") else percentiles(v)
                for a, v in d.items()
            },
        }
        for k, d in out.items()
    }


def run(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the complete December 17 TA session")
    OUT.mkdir(exist_ok=True, parents=True)
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("ZIP integrity failure")
        records, samples = boards(z)
        report = {
            "sha256": DIGEST,
            "front": records,
            "wrist": audit_lens(samples),
            "timing": timing(z),
        }
    (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    labels = ["163609", "163645", "163958", "164418"]
    frames = [cv2.imread(str(OUT / (t + ".jpg"))) for t in labels]
    cv2.imwrite(
        str(OUT / "placements.jpg"),
        np.vstack((np.hstack(frames[:2]), np.hstack(frames[2:]))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    run(parser.parse_args().archive)
