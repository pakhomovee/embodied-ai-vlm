"""Measure multi-view support for dense triangle centroids using the fitted cameras and a z-buffer."""

import argparse
import json

import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from scripts.validate_station_scan import read_model
from so101.simulator.walkthrough import scanned_scene
from so101.simulator.wrist import OPTICAL


def audit(station):
    asset = replay.ROOT / "assets/stations" / station
    out = replay.ROOT / "runs/walkthroughs" / station
    fit = json.loads((out / "registration.json").read_text())
    lines = (asset / "whole-scan.obj").read_text().splitlines()
    verts = np.array(
        [line.split()[1:] for line in lines if line.startswith("v ")], float
    )
    faces = np.array(
        [
            [int(v.split("/")[0]) - 1 for v in line.split()[1:]]
            for line in lines
            if line.startswith("f ")
        ]
    )
    points = verts[faces].mean(1)
    normals = np.cross(
        verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]
    )
    area = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(area, 1e-12)[:, None]
    poses, _, _, K, _ = read_model(out / "global/0")
    R = np.array(fit["rotation"])
    scene = scanned_scene(station)
    eye = scene.add_camera("Coverage", 360, 640, 0.9, 0.005, 3)
    eye.set_perspective_parameters(
        0.005, 3, K[0, 0] / 2, K[1, 1] / 2, K[0, 2] / 2, K[1, 2] / 2, 0
    )
    count = np.zeros(len(points), int)
    first = np.zeros_like(points)
    parallax = np.zeros(len(points))
    for cr, ct in poses.values():
        center = fit["metres_per_unit"] * R @ (-cr.T @ ct) + fit["translation"]
        rotation = cr @ R.T
        pose = np.eye(4)
        pose[:3, :3] = rotation.T @ OPTICAL.T
        pose[:3, 3] = center
        eye.entity.pose = sapien.Pose(pose)
        scene.update_render()
        eye.take_picture()
        depth = -eye.get_picture("Position")[:, :, 2]
        xyz = (points - center) @ rotation.T
        uv = xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-4) * K[0, 0] / 2 + K[:2, 2] / 2
        u, v = np.rint(uv).astype(int).T
        ray = center - points
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8)
        valid = (
            (u >= 0)
            & (u < 360)
            & (v >= 0)
            & (v < 640)
            & (xyz[:, 2] > 0.01)
            & ((ray * normals).sum(1) > 0.25)
        )
        valid &= abs(depth[v.clip(0, 639), u.clip(0, 359)] - xyz[:, 2]) < 0.006
        first[valid & (count == 0)] = ray[valid & (count == 0)]
        angle = np.rad2deg(np.arccos((first * ray).sum(1).clip(-1, 1)))
        parallax[valid] = np.maximum(parallax[valid], angle[valid])
        count += valid
    strong = (count >= 3) & (parallax >= 6)
    labels = np.where(strong, 2, np.where(count > 0, 1, 0))
    colors = np.array([[170, 58, 66], [255, 182, 72], [46, 176, 135]], np.uint8)
    with (out / "surface-coverage.ply").open("w") as stream:
        stream.write(
            f"ply\nformat ascii 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        np.savetxt(stream, verts, fmt="%.6f")
        np.savetxt(
            stream, np.column_stack((faces, colors[labels])), fmt="3 %d %d %d %d %d %d"
        )
    report = {
        label: float(area[labels == i].sum() / area.sum())
        for i, label in enumerate(["unverified", "single_or_narrow_view", "multiview"])
    }
    (out / "surface-coverage.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    audit(parser.parse_args().station)
