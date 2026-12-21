"""Render the single simultaneous checker capture, isolated from the older demo setup."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import sapien
from omegaconf import OmegaConf

from console.mt06_b import calibrate as c
from scripts.diagnostic_replay import OUT, PROFILE, optical_pose, replay, set_pose
from scripts.recover_checker import check, load


def board(scene, quality):
    pitch = quality["square_mm"] * 0.001
    R = np.array(quality["board_rotation"])
    mat = np.eye(4)
    mat[:2, :2] = R
    mat[:2, 3] = np.array(quality["board_center_mm"]) * 0.001
    frame = sapien.Pose(mat)
    builder = scene.create_actor_builder()
    builder.add_box_visual(
        frame * sapien.Pose([0, 0, 0.0004]), [0.14256, 0.1008, 0.0001], [0.96] * 3
    )
    for i in range(10):
        for j in range(7):
            if (i + j) % 2:
                p = frame * sapien.Pose([(i - 4.5) * pitch, (j - 3) * pitch, 0.0006])
                builder.add_box_visual(p, [pitch / 2, pitch / 2, 0.00005], [0.004] * 3)
    builder.build_static(name="Printed target")


def native_map(cam):
    # The console uses a tangent extension at normalized radius 0.7.
    pixels = np.indices((480, 640))[::-1].reshape(2, -1).T
    xy = c.rays(pixels)[:, :2]
    center = np.array([cam.width, cam.height]) / 2
    f = (center - 5) / np.max(np.abs(xy), axis=0)
    cam.set_perspective_parameters(cam.near, cam.far, *f, *center, 0)
    return (xy * f + center).astype("float32").reshape(480, 640, 2)


def edge_width(im):
    """Median horizontal 10-90% checker transition in the upper 350 rows."""
    widths = []
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    for y in range(10, 360, 3):
        v = gray[y].astype(float)
        for i in np.flatnonzero(np.diff((v > 120).astype(int))):
            if 25 < i < 615:
                line = v[i - 25 : i + 25]
                if abs(line[0] - line[-1]) < 120:
                    continue
                values = (line - line[0]) / (line[-1] - line[0])
                widths.append(np.sum((values > 0.1) & (values < 0.9)))
    return float(np.median(widths))


def render(path):
    fit = check(path)
    _, folder, data, _, _, state, sample = load(path)
    width = edge_width(cv2.imread(str(folder / "right_wrist.png")))
    sigma = max(0.25, width / 2.563)
    base = replay.replay_env("sort", 68, PROFILE)
    cfg = OmegaConf.merge(
        base.config,
        {
            "setup": {
                "cameras": {
                    **fit["top"],
                    "response": {"right": {"far_sigma_px": sigma}},
                },
                "arm": {"ta": {"right": {**fit["right"], "near_sigma_px": sigma}}},
            }
        },
    )
    base.close()
    pairs = []
    for after in (False, True):
        env = (
            replay.ENVS["sort"](cfg)
            if after
            else replay.replay_env("sort", 68, PROFILE)
        )
        try:
            replay.initialize(env, replay.cases(PROFILE)["sort", 68])
            world = env.world
            for cube in env.cubes.values():
                cube.body.entity.pose = sapien.Pose([0, 0, -1])
            board(world.scene, data["checker_fit"])
            angles = []
            for side, d in zip(("left", "right"), env.drives.values(), strict=True):
                values = np.array(state[side + "_arm"])
                values[5] = np.clip(values[5], *d.limits[5])
                angles.append(d.model_angles(values))
            set_pose(env, angles)
            if after:
                world.front_map = native_map(world.front)
            rendered = world.images(dual_arm=True)
            p, R = optical_pose(world.wrist)
            rays = (sample[1] * 0.001 - p) @ R
            pred = rays[:, :2] / rays[:, 2:] * world.wrist.get_intrinsic_matrix()[
                0, 0
            ] + [320, 240]
            print(
                "SAPIEN median corner error",
                np.median(np.linalg.norm(pred - sample[2], axis=1)),
            )
            print(
                "Checker transition width (real, sim)",
                width,
                edge_width(rendered["right_wrist"][:, :, ::-1]),
            )
            pairs.append(rendered)
        finally:
            env.close()
    rows = []
    for v in ("front", "right_wrist", "left_wrist"):
        row = [
            cv2.imread(str(folder / (v + ".png"))),
            *[im[v][:, :, ::-1] for im in pairs],
        ]
        rows.append(np.hstack(row))
    image = np.vstack(rows)
    header = np.full((50, 1920, 3), 23, np.uint8)
    for i, name in enumerate(
        (
            "December 17 recording",
            "Earlier Sort B model",
            "Checker fit   /   left unchanged",
        )
    ):
        cv2.putText(
            header, name, (i * 640 + 14, 34), 0, 0.87, (240, 240, 240), 1, cv2.LINE_AA
        )
    cv2.imwrite(
        str(OUT / "capture.jpg"),
        np.vstack((header, image)),
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    render(ap.parse_args().archive)
