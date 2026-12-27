"""Offline evaluation using only sent follower commands and a static initial scene."""

import argparse
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import (
    CONFIG,
    PHOTOMETRIC,
    PHYSICAL,
    PILOT,
    REFINED,
    ROOT,
    HomeCopy,
    phone_pose,
)

from .home_copy_outline import fit_outline
from .home_pilot_data import Trial, locate, placement

BASELINE = json.loads((ROOT / "configs/home_copy_baseline.json").read_text())
OUT = ROOT / "output/home-copy-sim"
TAKES = dict(
    zip(
        ("1", "2", "3a", "3b", "4", "5"),
        [
            "01-20261227-130504-814072",
            "02-20261227-130800-611748",
            "03-20261227-131037-205303",
            "03-20261227-131138-551841",
            "04-20261227-131407-399625",
            "05-20261227-131618-222769",
        ],
        strict=True,
    )
)


def read(label):
    folder = ROOT / "dataset/home-pilot" / TAKES[label]
    if not folder.is_dir():
        folder = ROOT / "runs/home-pilot" / TAKES[label]
    meta = json.loads((folder / "episode.json").read_text())
    rows = [
        json.loads(line)
        for line in (folder / "controls.jsonl").read_text().splitlines()
    ]
    targets = np.array(
        [[r["t"], *r["target"]] for r in rows if r["event"] == "command_sent"]
    )
    measured = np.array(
        [[r["t"], *r["joints"]["right_arm"]] for r in rows if r["event"] == "measured"]
    )
    return folder, meta, targets, measured


def initial(meta):
    if not meta["trial"]["color"]:
        return []
    p = np.array(meta["setup_detection"]["apparent_xy_mm"])
    # The segmented area includes top and side faces. Approximate mean ray height.
    eye = phone_pose(meta)[:3, 3]
    xy = p + (eye[:2] - p) * 20 / eye[2]
    return [(meta["trial"]["color"], *xy, 0)]


def yaw(folder, meta):
    if not meta["trial"]["color"]:
        return []
    image = cv.imread(str(folder / "initial.png"))
    return [color_heading(image, meta["setup_detection"]["uv"], meta["table_xy_to_uv"])]


def color_heading(image, uv, h):
    x, y = np.rint(uv).astype(int)
    image = image[y - 35 : y + 35, x - 35 : x + 35]
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 45)).astype(np.uint8)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    points = np.float32(max(contours, key=cv.contourArea) + [x - 35, y - 35])
    xy = cv.perspectiveTransform(points, np.linalg.inv(h))
    return (cv.minAreaRect(xy)[2] + 45) % 90 - 45


def scene_start(folder, meta, outline):
    blocks = initial(meta)
    if not blocks or not outline:
        return blocks, yaw(folder, meta)
    image = cv.imread(str(folder / "initial.png"))
    h = np.array(meta["table_xy_to_uv"])
    color, x, y, level = blocks[0]
    angle = color_heading(image, meta["setup_detection"]["uv"], h)
    x, y, angle = fit_outline(image, h, phone_pose(meta)[:3, 3], [x, y, angle])
    return [(color, x, y, level)], [angle]


def replay(
    label,
    config=CONFIG,
    sample=None,
    *,
    trace=None,
    visuals=None,
    perturb=(0, 0, 0),
    outline=None,
    score_outline=None,
):
    folder, meta, sent, measured = read(label)
    if outline is None:
        outline = config.get("fit_outline", False)
    if score_outline is None:
        score_outline = outline
    blocks, heading = scene_start(folder, meta, outline)
    if blocks:
        dx, dy, angle = perturb
        color, x, y, level = blocks[0]
        blocks = [(color, x + dx, y + dy, level)]
        heading[0] += angle
    sim = HomeCopy(
        blocks,
        measured[0, 1:],
        pilot=meta,
        config=config,
        visuals=sample is not None if visuals is None else visuals,
        yaw_deg=heading,
    )
    states, path = [], []
    i = j = 0
    while j < len(measured) or i < len(sent):
        t = sim.tick / sim.hz
        while i < len(sent) and sent[i, 0] <= t:
            sim.step(sent[i, 1:], 0)
            i += 1
        while j < len(measured) and measured[j, 0] <= t:
            states.append(sim.state)
            j += 1
        if sim.cubes:
            path.append(sim.cubes[0].pose.p * 1000)
        if sample:
            sample(sim, t)
        if j < len(measured) or i < len(sent):
            sim.step()
    if trace is not None:
        trace.append(np.array(states))
    error = np.abs(np.array(states) - measured[:, 1:])
    result = {"take": label, "commands": i, "mae": error.mean(axis=0).round(3).tolist()}
    result["operator"] = meta["outcome"]
    eye = phone_pose(meta, config["phone_K"])
    pts = np.column_stack((meta["marks_xy_mm"], np.zeros(5)))
    uv = (pts - eye[:3, 3]) @ eye[:3, :3] @ np.array(config["phone_K"]).T
    result["marker_rms_px"] = round(
        float(
            np.sqrt(
                np.mean(np.sum((uv[:, :2] / uv[:, 2:] - meta["marks_uv"]) ** 2, axis=1))
            )
        ),
        3,
    )
    if path:
        # Keep one independent benchmark for starts and final poses across profiles.
        eye = phone_pose(meta)
        result["initial_xy_mm"] = list(map(float, blocks[0][1:3]))
        result["initial_yaw_deg"] = float(heading[0])
        rotation = sim.cubes[0].pose.to_transformation_matrix()
        result["yaw_deg"] = round(
            float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])) + 45) % 90
            - 45,
            2,
        )
        dest = meta["trial"]["destination"]
        result.update(
            peak_lift_mm=round(float(np.max(path, axis=0)[2]) - 14.5, 2),
            end_mm=np.round(np.array(path[-1], float), 2).tolist(),
            target_error_mm=round(float(np.linalg.norm(path[-1][:2] - dest)), 2),
        )
        cap = cv.VideoCapture(str(folder / "phone.mp4"))
        cap.set(cv.CAP_PROP_POS_FRAMES, meta["streams"]["phone"]["frames"] - 1)
        ok, image = cap.read()
        cap.release()
        if not ok:
            raise OSError(folder)
        _, h, _ = locate(image, np.array(meta["marks_uv"]))
        obs = placement(image, h, Trial(**meta["trial"]))
        if obs is None:
            raise ValueError(f"No final cube found for {label}")
        xy = np.array(obs["apparent_xy_mm"])
        xy += (eye[:2, 3] - xy) * 20 / eye[2, 3]
        if score_outline:
            angle = color_heading(image, obs["uv"], h)
            x, y, heading = fit_outline(image, h, eye[:3, 3], [*xy, angle])
            xy = np.array([x, y])
            result["estimated_real_yaw_deg"] = float(heading)
        result["estimated_real_end_mm"] = xy.round(2).tolist()
        result["end_difference_mm"] = round(float(np.linalg.norm(path[-1][:2] - xy)), 2)
    return result


def add_profiles(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--physical", action="store_true", help="Use the compliant pad profile"
    )
    group.add_argument(
        "--refined", action="store_true", help="Use the refined pilot profile"
    )
    group.add_argument(
        "--photometric",
        action="store_true",
        help="Use refined dynamics and calibrated wrist lighting",
    )

    group.add_argument(
        "--pilot", action="store_true", help="Use the latest home pilot profile"
    )


def profile(physical=False, refined=False, photometric=False, pilot=False):
    if pilot:
        return "pilot", PILOT
    if photometric:
        return "photometric", PHOTOMETRIC
    if refined:
        return "refined", REFINED
    return ("physical", PHYSICAL) if physical else ("replay", CONFIG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="*", default=list(TAKES))
    add_profiles(parser)
    args = parser.parse_args()
    name, config = profile(args.physical, args.refined, args.photometric, args.pilot)
    rows = []
    for take in args.takes:
        rows.append(replay(take, config))
        print(rows[-1], flush=True)
    if args.takes == list(TAKES):
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
