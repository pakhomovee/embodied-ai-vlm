"""Offline FK and held-out projection checks using the local SO-101 assets. No hardware."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .follower_ranges import normalized
    from .inspect_follower import JOINTS
else:
    from follower_ranges import normalized
    from inspect_follower import JOINTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/mt01-wrist"
URDF = ROOT / "guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf"
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
SCALE = 360 / 4095


def transform(rotation, translation):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def chain():
    robot = ET.parse(URDF)
    result = []
    for name in JOINTS[:5]:
        j = robot.find(f"joint[@name='{name}']")
        org = j.find("origin")
        offset = np.fromstring(org.get("xyz"), sep=" ") * 1000
        xyz = np.fromstring(org.get("rpy"), sep=" ")
        r = np.eye(3)
        for rv in np.diag(xyz)[::-1]:
            r = r @ cv.Rodrigues(rv)[0]
        axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        result.append((transform(r, offset), axis))
    return result


ARM = chain()


def gripper(degrees):
    # Same base placement as the project station. All translations in millimetres.
    T = transform(np.eye(3), [22.36485, 0, 2.40026])
    for (fixed, axis), angle in zip(ARM, np.deg2rad(degrees[:5]), strict=True):
        T = T @ fixed
        T[:3, :3] = T[:3, :3] @ cv.Rodrigues(axis * angle)[0]
    return T


def mount(lens):
    T = np.array(lens["gripper_from_camera_sapien_m"], float)
    T[:3, 3] *= 1000
    T[:3, :3] = T[:3, :3] @ OPTICAL
    return T


def simulation_camera(lens, report):
    """Export the effective pose only. Simulated joint references stay unchanged."""
    T = np.array(report["gripper_from_opencv_camera_mm"], float)
    T[:3, :3] = T[:3, :3] @ OPTICAL.T
    T[:3, 3] /= 1000
    return {
        **{k: v for k, v in lens.items() if k != "angle_change_deg"},
        "mount_status": "Simulation sensitivity only. Effective transform with wrist roll referenced to 2047.5 ticks.",
        "gripper_from_camera_sapien_m": T.tolist(),
        "projection_after_px": report["tip_projection_px"],
    }


def project(T, xyz, K, D):
    local = (xyz - T[:3, 3]) @ T[:3, :3]
    if np.min(local[:, 2]) < 1:
        raise ValueError("Geometry places the target behind the lens")
    return cv.projectPoints(local, np.zeros(3), np.zeros(3), K, D)[0][:, 0]


def centroid(T, center, K):
    # Compare like with like: the centroid of the silhouette in the undistorted image.
    offsets = np.array([[a, b, c] for a in [-14.5, 14.5] for b in [-14.5, 14.5] for c in [-14.5, 14.5]])
    uv = project(T, center + offsets, K, None)
    hull = cv.convexHull(uv.astype(np.float32))
    moments = cv.moments(hull)
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def rms(residual):
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=-1))))


def table_residual(T, center, K, observed):
    """Horizontal displacement of a simulated cube giving the measured silhouette centroid."""
    trial = np.array(center, dtype=float)
    for _ in range(6):
        diff = centroid(T, trial, K) - observed
        jac = np.column_stack(
            [(centroid(T, trial + h, K) - centroid(T, trial - h, K)) / 2 for h in np.eye(3)[:2]]
        )
        if np.linalg.cond(jac) > 100:
            raise ValueError("Degenerate table projection")
        trial[:2] -= np.linalg.solve(jac, diff)
    if np.linalg.norm(centroid(T, trial, K) - observed) > 0.1:
        raise ValueError("Projection inversion did not converge")
    return trial[:2] - center[:2]


def pose_from_board(xyz, uv, K, D):
    success, r, t = cv.solvePnP(xyz, np.ascontiguousarray(uv), K, D)
    if not success:
        raise ValueError("Cannot estimate camera pose from corners")
    T = np.linalg.inv(transform(cv.Rodrigues(r)[0], t.ravel()))
    return T, rms(project(T, xyz, K, D) - uv)


def camera(ticks, M, params):
    # A roll-zero change is confounded with rotation of the camera bracket.
    # Hold the roll reference fixed and fit one combined wrist transform.
    q = (np.array(ticks[:5]) - 2047.5) * SCALE
    q[:4] += params[:4]
    delta = transform(cv.Rodrigues(np.deg2rad(params[4:7]))[0], params[7:10])
    return gripper(q) @ M @ delta


def fit(rows, M, K, D, *, fingertip=None):
    # Scales regularize poorly observed degrees of freedom. No motion is proposed.
    penalty = np.array([7.0, 7.0, 12.0, 8.0, 4.0, 4.0, 4.0, 6.0, 6.0, 6.0])

    def residual(x):
        r = [(project(camera(q, M, x), xyz, K, D) - uv).ravel() / np.sqrt(len(uv)) for q, uv, xyz in rows]
        if fingertip is not None:
            # One independent landmark in rectified wrist pixels. Its error has the
            # same weight as the RMS over one whole checkerboard view.
            point, pixel = fingertip
            local = M @ transform(cv.Rodrigues(np.deg2rad(x[4:7]))[0], x[7:10])
            r.append(project(local, np.asarray(point)[None], K, None)[0] - pixel)
        return np.concatenate([*r, x / penalty])

    x = np.zeros(10)
    step = np.eye(10) * 1.0e-4
    damping = 0.01
    for _ in range(24):
        r = residual(x)
        J = np.array([(residual(x + h) - r) / 1.0e-4 for h in step]).T
        a = J.T @ J
        dx = np.linalg.solve(a + damping * np.diag(np.diag(a)), -J.T @ r)
        if np.linalg.norm(dx) < 1.0e-6:
            break
        if np.linalg.norm(residual(x + dx)) < np.linalg.norm(r):
            x = x + dx
            damping *= 0.35
        else:
            damping *= 5
    return x


def observations(data, xyz, M, K, D):
    samples = []
    for row in data:
        ticks = np.array(row["ticks"])
        uv = np.array(row["xy_px"])
        expected = camera(ticks, M, np.zeros(10))
        pose, err = pose_from_board(xyz, uv, K, D)
        if np.trace(expected[:3, :3].T @ pose[:3, :3]) < 1:
            uv = uv[::-1]
            pose, err = pose_from_board(xyz, uv, K, D)
        if err > 1.5 or np.trace(expected[:3, :3].T @ pose[:3, :3]) < 2.4 or pose[2, 3] <= 0:
            raise ValueError(f"Check board correspondence at pose {len(samples) + 1} (RMS {err:.2f} px)")
        samples.append((ticks, uv, xyz))
    return samples


def analyze(batches, lens, profile, rest, *, fingertip=None):
    if sum(len(rows) for _, rows in batches) < 5:
        raise ValueError("Collect at least five distinct poses for cross-validation")
    K, D, M = np.array(lens["K"]), np.array(lens["D"]), mount(lens)
    obs = []
    for xy, rows in batches:
        xyz = np.column_stack([xy, np.zeros(54)])
        obs.extend(observations(rows, xyz, M, K, D))
    x = fit(obs, M, K, D, fingertip=fingertip)
    metrics = []
    for i, (ticks, uv, xyz) in enumerate(obs):

        def error(T, observed=uv, points=xyz):
            return rms(project(T, points, K, D) - observed)

        hold = fit(obs[:i] + obs[i + 1 :], M, K, D, fingertip=fingertip)
        metrics.append(
            {
                "pose": i + 1,
                "pnp_px": pose_from_board(xyz, uv, K, D)[1],
                "range_midpoint_px": error(gripper(normalized(profile, ticks)) @ M),
                "nominal_center_px": error(camera(ticks, M, np.zeros(10))),
                "fit_px": error(camera(ticks, M, x)),
                "held_out_px": error(camera(ticks, M, hold)),
            }
        )
    if len(rest) < 5 or np.max(np.ptp(rest[:, 2:8], 0)) > 6 or np.max(np.ptp(rest[:, 9:13], 0)) > 4:
        raise ValueError("Need stationary cube measurements")
    sample = np.median(rest, axis=0)
    ticks = sample[2:8]
    outside = {}
    for name, value in zip(JOINTS, ticks, strict=True):
        joint = profile[name]
        limit = np.clip(value, joint["range_min"], joint["range_max"])
        if value != limit:
            outside[name] = float(value - limit)
    cube = np.r_[sample[9:11], 14.5]
    measured = sample[11:13]
    comparison = {}
    for name, T in [
        ("range_midpoint", gripper(normalized(profile, ticks)) @ M),
        ("nominal_center", camera(ticks, M, np.zeros(10))),
        ("fit", camera(ticks, M, x)),
    ]:
        center = centroid(T, cube, K)
        comparison[name] = {"uv_px": center.tolist(), "error_px": float(np.linalg.norm(center - measured))}
        if name == "fit":
            diff = table_residual(T, cube, K, measured)
            comparison[name]["equivalent_table_xy_delta_mm"] = diff.tolist()
            comparison[name]["equivalent_table_error_mm"] = float(np.linalg.norm(diff))
    combined = M @ transform(cv.Rodrigues(np.deg2rad(x[4:7]))[0], x[7:])
    tip = project(combined, np.array([lens["fixed_point_mm"]]), K, D)[0]
    return {
        "status": "Offline diagnostic only. This fit cannot authorize robot motion.",
        "joint_order": list(JOINTS),
        "span_degrees": (np.ptp([t[:5] for t, _, _ in obs], axis=0) * SCALE).tolist(),
        "joint_bias_from_2047_5_degrees": x[:4].tolist(),
        "optical_frame_rotvec_degrees": x[4:7].tolist(),
        "optical_frame_translation_mm": x[7:].tolist(),
        "gripper_from_opencv_camera_mm": combined.tolist(),
        "tip_projection_px": tip.tolist(),
        "tip_annotation_px": lens["tip_native_px"],
        "per_pose": metrics,
        "summary_rms_px": {
            k: float(np.sqrt(np.mean([m[k] ** 2 for m in metrics]))) for k in metrics[0] if k != "pose"
        },
        "cube_check": {
            "table_xyz_mm": cube.tolist(),
            "measured_uv_px": measured.tolist(),
            "ticks": ticks.tolist(),
            "ticks_outside_candidate_range": outside,
            "predictions": comparison,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--board", type=Path, nargs="+", required=True)
    p.add_argument("--samples", type=Path, nargs="+", required=True)
    p.add_argument("--rest", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=OUT / "follower-candidate.json")
    p.add_argument("--wrist", type=Path, default=OUT / "wrist.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--sim-camera-out", type=Path, help="Optional camera-only pose for simulation sensitivity tests"
    )
    args = p.parse_args()
    batches = [
        (
            np.array(json.loads(board.read_text())["xy_mm"]),
            [json.loads(line) for line in sample.read_text().splitlines()],
        )
        for board, sample in zip(args.board, args.samples, strict=True)
    ]
    lens = json.loads(args.wrist.read_text())
    result = analyze(
        batches,
        lens,
        json.loads(args.profile.read_text()),
        np.loadtxt(args.rest, delimiter=",", ndmin=2),
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.sim_camera_out:
        with args.sim_camera_out.open("x") as stream:
            json.dump(simulation_camera(lens, result), stream, indent=2, allow_nan=False)
            stream.write("\n")
    if outside := result["cube_check"]["ticks_outside_candidate_range"]:
        print("Warning: resting readings outside offline profile (signed ticks)", outside)
    print("RMS (px)", result["summary_rms_px"])
    print("Cube (px)", result["cube_check"]["predictions"])
