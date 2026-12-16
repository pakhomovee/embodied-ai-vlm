"""Reproduce the 240 Hz moving-jaw impacts during Sort 28 closure."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.ta_robustness import offsets, replay, shifted
from so101.simulator import fingers


def box_hull_gap(vertices, triangles, half_size):
    """Signed SAT gap in box coordinates. Negative means intersection."""
    faces = vertices[triangles]
    edges = faces - np.roll(faces, 1, axis=1)
    normals = np.cross(edges[:, 0], edges[:, 1])
    crosses = np.cross(edges.reshape(-1, 1, 3), np.eye(3)).reshape(-1, 3)
    axes = np.vstack([np.eye(3), normals, crosses])
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-6]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    radius = abs(axes) @ half_size
    projected = axes @ vertices.T
    return np.maximum(projected.min(axis=1)-radius, -radius-projected.max(axis=1)).max()


def moving_gap_mm(cube, jaw):
    gaps = []
    for shape in jaw.get_collision_shapes():
        transform = (cube.pose.inv() * jaw.entity.pose * shape.local_pose).to_transformation_matrix()
        vertices = shape.vertices.astype(float) * shape.scale
        local = (vertices @ transform[:3, :3].T + transform[:3, 3]) * 1000
        gaps.append(box_hull_gap(local, shape.triangles.reshape(-1, 3), cube.shape.half_size*1000))
    return min(gaps)


def measure(row, model):
    env = replay.replay_env("sort", 28, "ta_contact")
    try:
        fingers.configure(env, model)
        path, commands = replay.initialize(env, row)
        cube = env.cubes["green"]
        moving, = [l for l in env.jaws_by_arm["left"] if "moving" in l.name]
        original = env.measure_tick
        tick = 0
        data = []

        def observe():
            nonlocal tick
            outcome = original()
            tick += 1
            frame = tick / env.substeps
            if 319 <= frame <= 335:
                points = [p for body, ps, _ in env.contacts(cube) if body == moving
                          for p in ps if env.loaded(p)]
                data.append(dict(
                    frame=frame, gap_mm=moving_gap_mm(cube, moving),
                    tilt_deg=np.degrees(np.arccos(np.clip(cube.pose.to_transformation_matrix()[2, 2], -1, 1))),
                    speed_rad_s=np.linalg.norm(cube.body.angular_velocity),
                    impulse_mNs=sum(np.linalg.norm(p.impulse)*1000 for p in points),
                    separation_mm=min((p.separation*1000 for p in points), default=None)))
            return outcome

        # Observe each existing scoring tick without adding a step or changing its result.
        with patch.object(env, "measure_tick", observe):
            for t, _ in enumerate(replay.replay_frames(env, path, commands), 1):
                if t >= 335:
                    break
        if len(data) != 16*env.substeps + 1:
            raise ValueError("Incomplete contact window")
        return data
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/ta-impact.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    row = replay.cases("ta_contact", green_fit=True)["sort", 28]
    with args.out.open("w", newline="") as stream:
        writer = None
        for dx, dy in offsets():
            for model in ("baseline", "patch"):
                for point in measure(shifted(row, dx, dy), model):
                    entry = dict(dx=dx, dy=dy, model=model, **point)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=entry, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(entry)


if __name__ == "__main__":
    main()
