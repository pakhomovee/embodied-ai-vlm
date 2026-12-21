"""Measure tape in registered phone images and compare fixed CAD with the dense scan."""

import itertools
import json
from collections import defaultdict

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.bake_station_table import ANNOTATIONS
from scripts.fit_walkthrough_pose import link_samples, scanned_surface
from scripts.validate_station_scan import read_model, triangulate
from so101.simulator.setup import default_station
from so101.simulator.walkthrough import set_walkthrough_pose


def sections(layout):
    near = layout.near_boundary_m + layout.tape_width_m / 2
    far = near + layout.clear_depth_m + layout.tape_width_m
    rails = layout.rail_centers
    for i, y in enumerate(rails):
        yield f"rail{i}", 1, y, np.linspace(near + 0.03, far - 0.03, 9)
    for name, x in [("near", near), ("far", far)]:
        yield (
            name,
            0,
            x,
            np.concatenate(
                [
                    np.linspace(a + 0.03, b - 0.03, 9)
                    for a, b in itertools.pairwise(rails)
                ]
            ),
        )


def hardware(directory, reg, poses, k, dist):
    labels = json.loads(
        (replay.ROOT / "configs/reconstruction/overhead_landmarks.json").read_text()
    )
    output = {}
    for name, obs in labels[directory.name].items():
        point = triangulate(obs, poses, k, dist)
        xyz = reg["metres_per_unit"] * (reg["rotation"] @ point) + reg["translation"]
        residual = []
        for frame, pixel in obs:
            rotation, t = poses[frame]
            uv = cv2.projectPoints(point, rotation, t, k, dist)[0].ravel()
            residual.append(float(np.linalg.norm(uv - pixel)))
        output[name] = {"xyz_mm": (xyz * 1000).tolist(), "residual_px": residual}
    return output


def rectangle_spacing(k, dist, pixels, depth_mm):
    """Infer width from an undistorted rectangular target and a known depth."""
    uv = cv2.undistortPoints(np.float32(pixels), k, dist).reshape(-1, 2)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    x, y = cv2.getPerspectiveTransform(unit, uv).T[:2]
    return depth_mm * np.linalg.norm(y) / np.linalg.norm(x)


def single_view_checks(profile, k, dist, layout):
    estimates = {}
    for view in ANNOTATIONS[profile]:
        pts = {(x, y): [2 * u, 2 * v] for x, y, u, v in view["anchors"]}
        for i in range(3):
            keys = [(0, i), (1, i), (1, i + 1), (0, i + 1)]
            if all(key in pts for key in keys):
                depth_mm = 1000 * (layout.clear_depth_m + layout.tape_width_m)
                spacing = rectangle_spacing(
                    k, dist, [pts[key] for key in keys], depth_mm
                )
                estimates[f"{view['frame']}_zone{i}"] = spacing
    return estimates


def phone_measurements(directory):
    reg = json.loads((directory / "registration.json").read_text())
    poses, _, _, k, dist = read_model(directory / "global/0")
    offsets = np.arange(-30, 30.1, 0.5)
    results = defaultdict(list)
    layout = default_station().layout
    for frame, (rotation, t) in poses.items():
        im = cv2.imread(str(directory / "fit" / f"{frame:05d}.jpg"), 0)
        rot = rotation @ np.array(reg["rotation"]).T
        trans = reg["metres_per_unit"] * t - rot @ reg["translation"]
        for name, axis, center, along in sections(layout):
            xyz = np.zeros((len(along), len(offsets), 3))
            xyz[:, :, axis] = center + offsets / 1000
            xyz[:, :, 1 - axis] = along[:, None]
            uv = cv2.projectPoints(xyz.reshape(-1, 3), rot, trans, k, dist)[0].reshape(
                *xyz.shape[:2], 2
            )
            inside = np.all((uv >= 1) & (uv < [718, 1278]), axis=(1, 2))
            inside &= (xyz[:, 60] @ rot[2] + trans[2]) > 0.1
            inside &= np.linalg.norm(uv[:, -1] - uv[:, 0], axis=1) > 40
            if not inside.any():
                continue
            profiles = cv2.remap(
                im, uv[inside].astype("float32"), None, cv2.INTER_LINEAR
            )
            edges = []
            for line in profiles:
                white = min(np.median(line[:9]), np.median(line[-9:]))
                black = np.percentile(line, 10)
                if white - black < 65:
                    continue
                dark = line < (white + black) / 2
                changes = np.flatnonzero(np.diff(dark))
                if (
                    len(changes) == 2
                    and not dark[0]
                    and 16 <= np.diff(changes)[0] <= 60
                ):
                    edges.append(center * 1000 + offsets[changes] + 0.25)
            if len(edges) >= 3:
                results[name].append(np.median(edges, axis=0))
    summary = {}
    for name, pairs in results.items():
        a = np.array(pairs)
        summary[name] = {
            "views": len(a),
            "edges": np.median(a, axis=0).tolist(),
            "width": float(np.median(a[:, 1] - a[:, 0])),
            "center_p10_p90": np.percentile(a.mean(1), [10, 90]).tolist(),
        }
    for a, b in [
        ("near", "far"),
        ("rail0", "rail1"),
        ("rail1", "rail2"),
        ("rail2", "rail3"),
    ]:
        if a in summary and b in summary:
            summary[a + "_" + b] = summary[b]["edges"][0] - summary[a]["edges"][1]
    return {
        "tape": summary,
        "overhead": hardware(directory, reg, poses, k, dist),
        "rectangle_spacing": single_view_checks(directory.name, k, dist, layout),
    }


def cube_extents(profile, xyz, bgr):
    """Bound the colored scan samples and subtract the surrounding local tabletop."""
    fit = json.loads(
        (
            replay.ROOT / "assets/stations" / profile / "walkthrough-pose.json"
        ).read_text()
    )
    b, g, r = bgr.astype(float).T
    z = xyz[:, 2]
    cubes = {}
    for color, info in fit["cubes"].items():
        center = 1000 * np.array(info["center_xy_m"])
        angle = np.deg2rad(info["yaw_deg"])
        xy = xyz[:, :2] - center
        distance = np.linalg.norm(xy, axis=1)
        table = (
            (distance > 27)
            & (distance < 48)
            & (abs(z) < 15)
            & (np.ptp(bgr, axis=1) < 32)
        )
        pigment = r - np.maximum(g, b) if color == "red" else g - np.maximum(r, b)
        mask = (distance < 25) & (z > -8) & (z < 60) & (pigment > 28)
        local = xy[mask] @ np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        if len(local) < 20 or table.sum() < 20:
            continue
        cubes[color] = {
            "samples": len(local),
            "extent_mm": np.ptp(local, axis=0).tolist(),
            "height_mm": float(np.percentile(z[mask], 95) - np.median(z[table])),
            "local_table_z_mm": float(np.median(z[table])),
        }
    return cubes


def surfaces(profile):
    xyz, bgr = scanned_surface(profile)
    xyz *= 1000
    x, y, z = xyz.T
    result = {"cubes": cube_extents(profile, xyz, bgr)}
    env = replay.replay_env("sort", None, profile)
    try:
        env.capture_images = False
        env.reset(seed=3)
        set_walkthrough_pose(env, profile)
        for side, drive in env.drives.items():
            arm = drive.arm
            root = arm.root_pose.p * 1000
            scan = xyz[
                (np.abs(y - root[1]) < 145)
                & (x > -100)
                & (x < 400)
                & (z > 12)
                & (z < 370)
            ]
            tree = cv2.flann_Index(
                np.ascontiguousarray(scan, "float32"), {"algorithm": 1, "trees": 4}
            )
            points = []
            for link, sample in link_samples(arm):
                pose = link.pose.to_transformation_matrix()
                points.append((sample @ pose[:3, :3].T + pose[:3, 3]) * 1000)
            cad = np.vstack(points)
            cad = cad[cad[:, 2] > 12]
            errors = {}
            for percent in (90, 95, 100, 105, 110):
                probe = root + (cad - root) * percent / 100
                _, d2 = tree.knnSearch(
                    np.ascontiguousarray(probe, "float32"), 1, params={"checks": 32}
                )
                errors[percent] = float(np.median(np.sqrt(d2)))
            result[side] = {
                "root": root.tolist(),
                "cad_z99": float(np.percentile(cad[:, 2], 99)),
                "scan_z99": float(np.percentile(scan[:, 2], 99)),
                "median_error": errors,
            }
        upper = xyz[(abs(x - 260) < 65) & (abs(y - 300) < 85) & (z > 320) & (z < 490)]
        result["overhead_samples"] = len(upper)
        if len(upper):
            result["overhead_z_percentiles"] = np.percentile(
                upper[:, 2], [5, 50, 95]
            ).tolist()
    finally:
        env.close()
    return result


if __name__ == "__main__":
    for profile in replay.WALKTHROUGHS:
        directory = replay.ROOT / "runs/walkthroughs" / profile
        data = dict(**phone_measurements(directory), surfaces=surfaces(profile))
        (directory / "dimensions.json").write_text(json.dumps(data, indent=2) + "\n")
