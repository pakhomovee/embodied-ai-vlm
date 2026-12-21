"""Fit static articulated review poses to the training scan, preserving archive calibration."""

import argparse
import json

import cv2
import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from so101.simulator.cameras import wrist_board_pose


def scanned_surface(station):
    asset = replay.ROOT / "assets/stations" / station
    rows = (asset / "whole-scan.obj").read_text().splitlines()
    verts = np.array([r.split()[1:] for r in rows if r.startswith("v ")], float)
    tex = np.array([r.split()[1:] for r in rows if r.startswith("vt ")], float)
    pairs = (
        np.array(
            [[v.split("/") for v in r.split()[1:]] for r in rows if r.startswith("f ")],
            int,
        )
        - 1
    )
    mesh = verts[pairs[:, :, 0]]
    areas = np.linalg.norm(
        np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0]), axis=1
    )
    rng = np.random.default_rng(42)
    idx = rng.choice(len(mesh), 120000, p=areas / areas.sum())
    weights = rng.dirichlet([1, 1, 1], len(idx))
    xyz = np.einsum("ij,ijk->ik", weights, mesh[idx])
    uv = np.einsum("ij,ijk->ik", weights, tex[pairs[idx, :, 1]])
    texture = cv2.imread(str(asset / "scan-color.jpg"))
    col = np.rint(uv[:, 0] * (texture.shape[1] - 1)).astype(int)
    row = np.rint((1 - uv[:, 1]) * (texture.shape[0] - 1)).astype(int)
    return xyz, texture[row, col]


def link_samples(arm):
    rng = np.random.default_rng(27)
    result = []
    for link in arm.links:
        body = link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        triangles = []
        if body is None:
            continue
        for shape in body.render_shapes:
            if not hasattr(shape, "scale"):
                continue
            transform = shape.local_pose.to_transformation_matrix()
            for part in shape.parts:
                v = (part.vertices * shape.scale) @ transform[:3, :3].T + transform[
                    :3, 3
                ]
                triangles.extend(v[part.triangles])
        if not triangles:
            continue
        tri = np.array(triangles)
        areas = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        n = 250 if link.name != "base_link" else 500
        idx = rng.choice(len(tri), n, p=areas / areas.sum())
        points = np.einsum("ij,ijk->ik", rng.dirichlet([1, 1, 1], n), tri[idx])
        result.append((link, points))
    return result


def arm_fit(arm, scan, root_height, board=None):
    samples = link_samples(arm)
    index = cv2.flann_Index(
        np.ascontiguousarray(scan, "float32"), {"algorithm": 1, "trees": 2}
    )
    home = arm.qpos.copy()
    position = arm.root_pose.p.copy()
    position[2] = root_height
    gripper = next(link.entity for link in arm.links if link.name == "gripper_link")
    rear = wrist_board_pose() * sapien.Pose([-0.0011, 0, 0])
    jaws = [
        link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        for link in arm.links
        if link.name in ("gripper_link", "moving_jaw_so101_v1_link")
    ]
    limits = arm.get_qlimits()

    # Keep both feet seated on the table while fitting planar offsets and yaw.
    def place(delta):
        q = home + np.deg2rad(delta[:6])
        yaw = np.deg2rad(delta[-1])
        pose = sapien.Pose(
            position + 0.001 * np.r_[delta[6:8], 0], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        )
        arm.set_root_pose(pose)
        arm.set_qpos(q)
        return q, pose

    def board_error():
        if board is None:
            return 0.0
        center = (gripper.pose * rear).p
        return float(1000 * np.linalg.norm(center - board.mean(0)))

    def objective(delta):
        q, _ = place(delta)
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            return 1e4
        # A partial scan can pull the tips through the table. Check the full
        # visual meshes, including vertices missed by surface sampling.
        lowest = min(body.compute_global_aabb_tight()[0, 2] for body in jaws)
        if lowest < 0.0001:
            return 1000 + (0.0001 - lowest) * 1000
        transformed = []
        for link, points in samples:
            m = link.pose.to_transformation_matrix()
            transformed.append(points @ m[:3, :3].T + m[:3, 3])
        points = np.ascontiguousarray(np.vstack(transformed), "float32")
        _, d2 = index.knnSearch(points, 1, params={"checks": 16})
        # Truncation limits the influence of unobserved parts of white printed surfaces.
        return (
            0.5 * board_error()
            + np.mean(np.minimum(np.sqrt(d2) * 1000, 25))
            + 0.004 * np.linalg.norm(delta)
        )

    base = np.zeros(9)
    before = objective(base)
    initial_board_error = board_error()
    best = before
    bounds = np.array([40, 40, 45, 50, 45, 45, 50, 50, 18])
    for step in (10, 5, 2, 1, 0.5):
        for _ in range(6):
            changed = False
            for j in range(len(base)):
                candidates = []
                for sign in (-1, 1):
                    d = base.copy()
                    d[j] = np.clip(d[j] + sign * step, -bounds[j], bounds[j])
                    candidates.append((objective(d), d))
                value, d = min(candidates, key=lambda item: item[0])
                if value < best - 1e-4:
                    base, best, changed = d, value, True
            if not changed:
                break
    q, pose = place(base)
    if best >= 1000:
        raise ValueError("No feasible walkthrough pose above the tabletop")
    return {
        "board_center_before_mm": initial_board_error if board is not None else None,
        "board_center_after_mm": board_error() if board is not None else None,
        "qpos_rad": q.tolist(),
        "root_xyz_m": pose.p.tolist(),
        "root_wxyz": pose.q.tolist(),
        "fit_objective_before": before,
        "fit_objective_after": best,
    }


def cube_pose(xyz, bgr, color):
    b, g, r = bgr.astype(float).T
    target = r if color == "red" else g
    others = np.maximum(g if color == "red" else r, b)
    x, y, z = xyz.T
    valid = (
        (target > 60)
        & (target - others > 28)
        & (x > 0.12)
        & (x < 0.40)
        & (y > 0)
        & (y < 0.60)
        & (z > -0.01)
        & (z < 0.075)
    )
    pts = xyz[valid, :2]
    if len(pts) < 20:
        raise ValueError(f"No clear {color} surface cluster")
    center = np.median(pts, 0)
    pts = pts[np.linalg.norm(pts - center, axis=1) < 0.035]
    (x, y), _, yaw = cv2.minAreaRect(pts.astype("float32"))
    return {"center_xy_m": [x, y], "yaw_deg": yaw, "scan_samples": len(pts)}


def fit(station):
    xyz, bgr = scanned_surface(station)
    env = replay.replay_env("sort", None, station)
    try:
        env.capture_images = False
        env.reset(seed=3)
        fit = {}
        registration = json.loads(
            (
                replay.ROOT / "runs/walkthroughs" / station / "registration.json"
            ).read_text()
        )
        for side, drive in env.drives.items():
            lateral = drive.arm.root_pose.p[1]
            x, y, z = xyz.T
            valid = (
                (x > -0.10)
                & (x < 0.4)
                & (abs(y - lateral) < 0.14)
                & (z > 0.012)
                & (z < 0.37)
            )
            board = (
                np.array(registration["right_board_corners_world_m"])
                if side == "right"
                else None
            )
            fit[side] = arm_fit(drive.arm, xyz[valid], env.station.layout.root_height_m, board)
        fit["cubes"] = {c: cube_pose(xyz, bgr, c) for c in ("red", "green")}
        path = replay.ROOT / "assets/stations" / station / "walkthrough-pose.json"
        path.write_text(json.dumps(fit, indent=2))
        print(fit)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    fit(parser.parse_args().station)
