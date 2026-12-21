"""Measure the upper color boundary and simulated object attitude through a grasp."""

import csv

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.verify_sensor_render import OUT
from scripts.verify_ta_cameras import recording


def boundary(bgr, green=False):
    b, g, r = bgr.astype(np.int16).transpose(2, 0, 1)
    mask = (
        ((g > 55) & (g - np.maximum(r, b) > 24))
        if green
        else ((r > 65) & (r - np.maximum(g, b) > 40))
    )
    contours, _ = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours or max(map(cv2.contourArea, contours)) < 1200:
        return None, None
    largest = cv2.drawContours(
        np.zeros_like(b, dtype="uint8"), [max(contours, key=cv2.contourArea)], -1, 1, -1
    )
    y = largest.argmax(axis=0)
    x = np.arange(len(y))
    usable = (x >= 265) & (x <= 375) & (y > 0)
    if usable.sum() < 70:
        return None, None
    vx, vy, _, _ = cv2.fitLine(
        np.float32(np.column_stack([x[usable], y[usable]])),
        cv2.DIST_HUBER,
        0,
        0.01,
        0.01,
    ).ravel()
    return int(y[320]) or None, round(float(np.degrees(np.arctan2(vy, vx))), 2)


def run(episode, side, center):
    profile = "station_8490"
    view = side + "_wrist"
    green = side == "left"
    env = replay.replay_env("sort", episode, profile)
    try:
        path, requests = replay.initialize(env, replay.cases(profile)["sort", episode])
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        times = list(range(center - 12, center + 13))
        video = recording("sort", episode, view, times, len(path))
        cube = env.cubes["green" if green else "red"]
        panels = []
        for t in range(times[-1] + 1):
            if t:
                next(steps)
            if t not in video:
                continue
            sim = env.world.images(dual_arm=True)[view][:, :, ::-1]
            real = video[t]
            r, ra = boundary(real, green)
            s, sa = boundary(sim, green)
            if t - center in [-12, -6, -2, 0, 2, 6, 12]:
                tile = cv2.resize(
                    np.vstack([real, sim]), (240, 360), interpolation=cv2.INTER_AREA
                )
                cv2.putText(
                    tile, f"{t}", (7, 22), 0, 0.55, (0, 130, 245), 2, cv2.LINE_AA
                )
                panels.append(tile)
            yield [
                episode,
                side,
                t,
                t - center,
                r,
                s,
                ra,
                sa,
                *cube.pose.p.tolist(),
                *cube.pose.q.tolist(),
            ]
        cv2.imwrite(str(OUT / f"sort-{episode}-{side}.jpg"), np.hstack(panels))
    finally:
        env.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "pickup.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "episode",
                "side",
                "frame",
                "delta",
                "real_y",
                "sim_y",
                "real_deg",
                "sim_deg",
                "x",
                "y",
                "z",
                "qw",
                "qx",
                "qy",
                "qz",
            ]
        )
        for event in [
            (43, "right", 76),
            (68, "right", 110),
            (43, "left", 179),
            (68, "left", 245),
        ]:
            writer.writerows(run(*event))
