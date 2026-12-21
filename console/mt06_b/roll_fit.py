"""Offline front-view jaw silhouette experiment. No motion and no applied offsets."""

import argparse
import json
from functools import cache
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from . import calibrate as c
else:
    import calibrate as c

ANGLES = np.arange(-15.0, 15.01, 0.5)


@cache
def geometry():
    with np.load(
        Path(__file__).with_name("jaw_outline.npz"), allow_pickle=False
    ) as archive:
        return dict(archive)


def tips(opening):
    mesh = geometry()
    pivot = mesh["pivot"]
    angle = np.interp(opening, [0, 100], mesh["limits"])
    rotation = pivot[:3, :3] @ cv.Rodrigues(mesh["axis"] * angle)[0]
    moving = np.einsum("ij,nj->ni", rotation, mesh["moving"]) + pivot[:3, 3]
    return (mesh["fixed"], moving)


def outlines(q, side, model, project, angles=ANGLES):
    # Apply absolute roll offset about the gripper's local z axis. No wrist
    # camera extrinsics or fitted optical roll enter this projection.
    p, r = c.gripper_pose(
        q, side, {**model, "joint_delta_deg": [*model["joint_delta_deg"][:4], 0.0]}
    )
    turns = np.array(
        [cv.Rodrigues(np.array([0.0, 0.0, np.deg2rad(a)]))[0] for a in angles]
    )
    curves = []
    jaws = tips(q[5])
    for jaw in jaws:
        xyz = np.einsum("ij,tjk,nk->tni", r, turns, jaw) + p
        uv = project(xyz.reshape(-1, 3)).reshape(len(turns), -1, 2)
        if not np.isfinite(uv).all():
            raise ValueError("Invalid projected jaw")
        curves.append(uv.astype(np.float32))
    for pair in zip(*curves, strict=True):
        lines = []
        for jaw, uv in zip(jaws, pair, strict=True):
            ids = cv.convexHull(uv, returnPoints=False).ravel()
            # Exclude artificial edges at the cut through the jaw body.
            a, b = uv[ids], uv[np.roll(ids, -1)]
            z = jaw[ids, 2]
            points = []
            for u, v, keep in zip(
                a, b, np.minimum(z, np.roll(z, -1)) < -58, strict=True
            ):
                if keep:
                    points.extend(
                        np.linspace(
                            u, v, max(1, int(np.linalg.norm(u - v))), endpoint=False
                        )
                    )
            if len(points) < 8:
                raise ValueError("Insufficient finger outline")
            lines.append(
                np.asarray(points)[np.linspace(0, len(points) - 1, 70).astype(int)]
            )
        yield np.stack(lines)


def estimate(image, q, side, model, project):
    h, w = image.shape[:2]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (3, 3), 0), 35, 85)
    if not edges.any():
        raise ValueError("No edges")
    distance = cv.distanceTransform(255 - edges, cv.DIST_L2, 5)
    # A shared image shift absorbs modest base and camera translation error.
    # Require both jaws to match with the same shift. Clip outliers so the
    # hidden edge of a finger cannot dominate the visible outlines.
    radius = round(w / 80)
    shifts = (
        np.mgrid[-radius : radius + 1 : 2, -radius : radius + 1 : 2].reshape(2, -1).T
    )
    scale = w / 640
    results = []
    for angle, lines in zip(ANGLES, outlines(q, side, model, project), strict=True):
        xy = np.rint(lines).astype(int)
        x, y = xy.reshape(-1, 2).T
        # Both arms approach opposite frame edges in the lab. Only score
        # visible pixels and require at least half the outline of each jaw.
        u, v = x + shifts[:, :1], y + shifts[:, 1:2]
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        count = valid.reshape(len(shifts), 2, -1).sum(axis=-1)
        d = distance[v.clip(0, h - 1), u.clip(0, w - 1)] / scale
        per_jaw = (np.minimum(d, 5.0) * valid).reshape(len(shifts), 2, -1).sum(
            -1
        ) / count.clip(min=1)
        scores = per_jaw.mean(axis=1) + 0.1 * np.linalg.norm(shifts, axis=1) / radius
        scores[count.min(axis=1) < lines.shape[1] / 2] = np.inf
        if not np.isfinite(scores).any():
            continue
        idx = scores.argmin()
        results.append((scores[idx], angle, shifts[idx], lines, per_jaw[idx]))
    if len(results) < len(ANGLES) // 2:
        raise ValueError("Jaw search clipped by frame")
    score, angle, shift, lines, costs = min(results, key=lambda row: row[0])
    competing = min(v[0] for v in results if abs(v[1] - angle) >= 4)
    reasons = []
    if results[0][1] > angle - 4 or results[-1][1] < angle + 4:
        reasons.append("limited visible range")
    if abs(angle) >= 14 or max(abs(shift)) >= radius:
        reasons.append("search boundary")
    if max(costs) > 1.8:
        reasons.append("weak jaw edges")
    if competing - score < 0.12:
        reasons.append("ambiguous angle")
    overlay = image.copy()
    for pts, color in zip(lines, [(40, 240, 40), (30, 130, 255)], strict=True):
        for pt in np.rint(pts + shift).astype(int):
            cv.circle(overlay, tuple(pt), 1, color, -1)
    return dict(
        candidate_deg=float(angle),
        shift_px=shift.tolist(),
        edge_cost=float(score),
        alternative_gap=float(competing - score),
        excluded=reasons,
    ), overlay


def read(path):
    return json.loads(path.read_text())


def analyze(rows, side, model, project, output):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, q, path in rows:
        if not path.is_file():
            continue
        image = cv.imread(str(path))
        if image is None:
            continue
        try:
            result, overlay = estimate(
                image, np.asarray(q, float), side, model, project
            )
            cv.imwrite(str(output / f"{name}.png"), overlay)
        except ValueError as exc:
            result = {"excluded": [str(exc)]}
        records.append(dict(view=name, measured_roll_deg=q[4], **result))
    good = [row for row in records if not row["excluded"]]
    report = dict(
        side=side, applied=False, views=records, usable=len(good), estimate_deg=None
    )
    if len(good) >= 3 and np.ptp([row["measured_roll_deg"] for row in good]) >= 8:
        angles = np.array([row["candidate_deg"] for row in good])
        report["spread_deg"] = float(np.ptp(angles))
        if np.ptp(angles) <= 4:
            report["estimate_deg"] = float(np.median(angles))
    c.save_json(output / "roll.json", report)
    print(
        f"{side} front roll diagnostic: {len(good)}/{len(records)} usable, estimate {report['estimate_deg']} deg. Not applied. {output}"
    )
    return report


def analyze_ta(run):
    _, pose = c.load_pose(run)
    fit = read(run / "wrist_fit.json")
    side = fit["side"]
    model = fit["candidate_setup"]["arm"]["ta"][side]
    rows = [
        (
            d.name,
            read(d / "state.json")["measured"][0 if side == "left" else -1],
            d / "front.png",
        )
        for d in sorted(run.glob("pose-*"))
    ]
    return analyze(
        rows, side, model, lambda xyz: c.project(xyz, pose), run / "front-roll"
    )


def home_camera(run, cfg):
    if "board_folder" in cfg:
        folder = Path(cfg["board_folder"])
    elif (run / "accepted_board.json").is_file():
        folder = run / read(run / "accepted_board.json")["folder"]
    else:
        boards = list(run.glob("board-*/home_calibration.json"))
        if len(boards) != 1:
            raise ValueError("Need a unique registered home board folder")
        folder = boards[0].parent
    return read(folder / "home_calibration.json")


def analyze_home(run, output):
    cfg = read(run / "settings.json")
    front = home_camera(run, cfg)

    def project(xyz):
        cam = np.einsum(
            "ij,nj->ni", front["world_to_cv_rotation"], xyz - front["camera_center_mm"]
        )
        return cv.projectPoints(
            cam,
            np.zeros(3),
            np.zeros(3),
            np.array(front["raw_K"]),
            np.array(front["distortion"]),
        )[0][:, 0]

    angles = cfg["manual_deg"]
    comparison = run / "comparison.json"
    if comparison.exists() and read(comparison)["improves_held_out_mean"]:
        angles = read(comparison)["fitted_deg"]
    model = dict(root_delta_world_mm=[0, -119, 0], joint_delta_deg=[*angles, 0])
    rows = []
    for pattern, filename in [
        ("reference-*", "measurement.json"),
        ("pose-*", "state.json"),
    ]:
        for d in sorted(run.glob(pattern)):
            if (d / "front_time.json").is_file() and abs(
                read(d / "front_time.json")["skew_s"]
            ) > c.LIMITS.position.camera_skew_s:
                continue
            if (d / filename).is_file():
                rows.append((d.name, read(d / filename)["q"], d / "front.png"))
    return analyze(rows, "right", model, project, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analyze_home(args.session, args.output or args.session / "front-roll")
