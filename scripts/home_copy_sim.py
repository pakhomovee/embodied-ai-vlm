"""Render, explore or compare the home scene without opening any hardware."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import (
    CONFIG,
    INSPECT,
    INSPECT_TALL,
    START,
    HomeCopy,
    bonus,
    look_at,
)

from .home_copy_plan import plan
from .home_copy_replay import OUT, TAKES, add_profiles, profile, read, scene_start


def save(name, rgb):
    OUT.mkdir(exist_ok=True, parents=True)
    if not cv.imwrite(str(OUT / name), rgb[:, :, ::-1]):
        raise OSError(name)


def comparison(label, t, samples, config=CONFIG):
    folder, meta, _, measured = read(label)
    frames = [json.loads(s) for s in (folder / "frames.jsonl").read_text().splitlines()]
    blocks, heading = scene_start(folder, meta, config.get("fit_outline", False))
    sim = HomeCopy(
        blocks,
        measured[0, 1:],
        pilot=meta,
        config=config,
        yaw_deg=heading,
    )
    rows = []
    for view in ("phone", "wrist"):
        lag = config.get("wrist_lag_s", 0) if view == "wrist" else 0
        stamp = min(
            (f for f in frames if f["camera"] == view),
            key=lambda f: abs(f["t"] - lag - t),
        )
        video = cv.VideoCapture(str(folder / (view + ".mp4")))
        video.set(cv.CAP_PROP_POS_FRAMES, stamp["frame"])
        ok, raw = video.read()
        video.release()
        if not ok:
            raise OSError(view)
        # Compare pre-contact views at received encoder positions. No inferred object motion.
        q = [
            np.interp(stamp["t"] - lag, measured[:, 0], joint)
            for joint in measured[:, 1:].T
        ]
        sim.place_arm(q)
        pair = [raw[:, :, ::-1], sim.render(view, samples)]
        if view == "phone":
            pair = [im[0:720, 60:1020] for im in pair]
        rows.append(
            np.hstack(
                [cv.resize(im, (640, 480), interpolation=cv.INTER_AREA) for im in pair]
            )
        )
    image = np.vstack(rows)
    header = np.full((52, 1280, 3), (22, 30, 36), np.uint8)
    for x, caption in [
        (18, f"RECORDED     /     {label}     {t:.2f} s"),
        (658, "SIMULATED     /     measured joints"),
    ]:
        cv.putText(
            header,
            caption,
            (x, 34),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (232, 241, 244),
            1,
            cv.LINE_AA,
        )
    save(f"comparison-{label}.jpg", np.vstack((header, image)))


def explore(sim):
    view, azimuth, elevation, radius = "overview", -2.1, 0.55, 0.72
    while True:
        center = np.array([0.175, 0, 0.105])
        direction = np.array(
            [
                np.cos(azimuth) * np.cos(elevation),
                np.sin(azimuth) * np.cos(elevation),
                np.sin(elevation),
            ]
        )
        sim.views["overview"].entity.pose = look_at(center + direction * radius, center)
        im = sim.render(view, 4)
        cv.imshow(
            "Home SO-101   |   1 orbit   2 phone   3 wrist   WASD rotate   +/- zoom   Q quit",
            im[:, :, ::-1],
        )
        key = cv.waitKey(0) & 255
        if key in (27, ord("q")):
            break
        c = chr(key)
        if c in "123":
            view = ("overview", "phone", "wrist")[int(c) - 1]
        azimuth += 0.15 * ((c == "a") - (c == "d"))
        elevation = np.clip(elevation + 0.1 * ((c == "w") - (c == "s")), 0.1, 1.55)
        radius = np.clip(radius + 0.05 * ((c == "-") - (c in "+=")), 0.25, 1.0)
    cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Initialize in the simulated wrist inspection pose",
    )
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--build", type=Path, help="Existing columns/uncertain JSON contract"
    )
    layout.add_argument("--pole", nargs="+", choices=["red", "green", "blue", "yellow"])
    parser.add_argument("--compare", choices=list(TAKES))
    parser.add_argument("--time", type=float, default=0.0)
    add_profiles(parser)
    args = parser.parse_args()
    _, config = profile(args.physical, args.refined, args.photometric, args.pilot)
    if args.compare:
        comparison(args.compare, args.time, args.samples, config)
        return
    blocks = bonus()
    if args.build or args.pole:
        report = (
            json.loads(args.build.read_text())
            if args.build
            else {"columns": [args.pole], "uncertain": False}
        )
        plan(report, ["red", "green", "blue", "yellow"])
        blocks = bonus(columns=report["columns"])
    inspect_pose = INSPECT_TALL if max(b[3] for b in blocks) >= 4 else INSPECT
    sim = HomeCopy(blocks, config=config, start=inspect_pose if args.inspect else START)
    sim.step(ticks=sim.hz)
    for view in sim.views:
        save(
            ("inspect-" if args.inspect else "") + view + ".png",
            sim.render(view, args.samples),
        )
    save("inspect-policy.png" if args.inspect else "policy.png", sim.observe()["phone"])
    if args.view:
        explore(sim)


if __name__ == "__main__":
    main()
