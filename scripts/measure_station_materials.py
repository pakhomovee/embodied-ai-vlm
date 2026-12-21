"""Measure paired tape centers, widths and exposed-region colors in reserved front views."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import recording
from so101.simulator.front import sensor_pixel
from so101.simulator.wrist import OPTICAL


def scanlines(env):
    camera, layout = env.station.cameras, env.station.layout
    pose = env.world.front.global_pose.to_transformation_matrix()
    K = np.array(
        [[camera.fx_px, 0, camera.cx_px], [0, camera.fy_px, camera.cy_px], [0, 0, 1.0]]
    )

    def pixel(x, y):
        ray = OPTICAL.T @ pose[:3, :3].T @ (np.array([x, y, 0]) - pose[:3, 3])
        return sensor_pixel(
            ray[:2] / ray[2],
            K,
            np.array(camera.distortion),
            camera.front_edge_radius_px,
        )

    near = layout.near_boundary_m + layout.tape_width_m / 2
    far = near + layout.clear_depth_m + layout.tape_width_m
    for i, rail in enumerate(layout.rail_centers):
        for fraction in (0.25, 0.5, 0.75):
            x = near + fraction * (far - near)
            middle = pixel(x, rail)
            direction = pixel(x, rail + 0.001) - middle
            yield (
                ("outer" if i in (0, 3) else "interior"),
                i,
                fraction,
                middle,
                direction / np.linalg.norm(direction),
            )


def stripe(frame, center, normal):
    offsets = np.linspace(-30, 30, 121)
    pixels = center + offsets[:, None] * normal
    h, w = frame.shape[:2]
    inside = ((pixels >= 0) & (pixels < [w - 1, h - 1])).all(axis=1)
    offsets, pixels = offsets[inside], pixels[inside]
    if len(offsets) < 20:
        return None
    samples = cv2.remap(
        frame,
        pixels[:, 0, None].astype("float32"),
        pixels[:, 1, None].astype("float32"),
        cv2.INTER_LINEAR,
    )[:, 0]
    gray = cv2.cvtColor(samples[:, None], cv2.COLOR_BGR2GRAY)[:, 0].astype(float)
    white = min(np.median(gray[:8]), np.median(gray[-8:]))
    black = np.percentile(gray, 12)
    if white - black < 60:
        return None
    dark = gray < (black + white) / 2
    edges = np.flatnonzero(np.diff(np.r_[False, dark, False])).reshape(-1, 2)
    candidates = [
        (a, b) for a, b in edges if a > 0 and b < len(gray) and 4 < (b - a) / 2 < 27
    ]
    if not candidates:
        return None
    a, b = min(candidates, key=lambda pair: abs(offsets[(pair[0] + pair[1]) // 2]))
    if abs(offsets[(a + b) // 2]) > 12:
        return None
    return (
        (offsets[a] + offsets[b - 1]) / 2,
        (b - a) / 2,
        np.median(samples[a:b], axis=0),
        np.median(np.vstack((samples[:8], samples[-8:])), axis=0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    parser.add_argument(
        "--fit", action="store_true", help="Sample disjoint calibration episodes"
    )
    parser.add_argument("--output", type=Path, help="Override the CSV destination")
    parser.add_argument("--archive-top", action="store_true")
    args = parser.parse_args()
    out = replay.ROOT / "runs/walkthroughs" / args.station / "tape.csv"
    if args.fit:
        out = out.with_name("tape-fit.csv")
    if args.output:
        out = args.output
    with out.open("w") as stream:
        writer = None
        for (task, episode), row in replay.cases(args.station).items():
            if episode % 10 != 0 if args.fit else episode % 5 != 3:
                continue
            env = replay.replay_env(task, episode, args.station, archive_top=args.archive_top)
            try:
                path, _ = replay.initialize(env, row)
                real = recording(task, episode, "front", {0}, len(path))[0]
                sim = env.world.images()["front"][:, :, ::-1]
                for category, i, f, center, normal in scanlines(env):
                    a, b = [stripe(im, center, normal) for im in (real, sim)]
                    result = {
                        "task": task,
                        "episode": episode,
                        "rail": i,
                        "category": category,
                        "fraction": f,
                        "real_visible": int(a is not None),
                        "sim_visible": int(b is not None),
                        "center_error_px": None,
                        "width_error_px": None,
                    }
                    for group in ("tape", "table"):
                        for color in ("b", "g", "r"):
                            result[group + "_" + color + "_difference"] = None
                            result[group + "_" + color + "_real"] = None
                            result[group + "_" + color + "_sim"] = None
                    if a is not None and b is not None:
                        result.update(
                            center_error_px=abs(a[0] - b[0]),
                            width_error_px=abs(a[1] - b[1]),
                        )
                        for j, group in enumerate(("tape", "table"), 2):
                            for k, color in enumerate("bgr"):
                                result[group + "_" + color + "_difference"] = (
                                    b[j][k] - a[j][k]
                                )
                                result[group + "_" + color + "_real"] = a[j][k]
                                result[group + "_" + color + "_sim"] = b[j][k]
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=result)
                        writer.writeheader()
                    writer.writerow(result)
            finally:
                env.close()


if __name__ == "__main__":
    main()
