"""Reproduce the TA demonstration alignment experiment entirely in SAPIEN.

The inputs are saved TA states, saved jaw requests and the first front image.
Only the offline scene and the local state array are adjusted. No policy is run.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import sapien

from scripts import camera_pairs as pairs
from so101.simulator.wrist import OPTICAL

RECORDS = Path(__file__).resolve().parents[1] / "experiments" / "records"
FIT = json.loads((RECORDS / "ta-replay-calibration.json").read_text())


def align(env, q, variant):
    """q was already converted to radians by camera_pairs.ta_episode."""
    for index, (side, drive) in enumerate(env.drives.items()):
        if drive.names[:5] != FIT["joint_order"]:
            raise ValueError("Unexpected arm joint order")
        fit = FIT[side]
        if variant == "baseline":
            continue
        key = "tick2048_comparison_deg" if variant == "tick" else "joint_delta_deg"
        q[:, index, drive.indices[:5]] += np.deg2rad(fit[key])
        if variant == "seat":
            root = drive.arm.get_root_pose()
            delta = np.asarray(fit["root_delta_world_mm"]) / 1000
            drive.arm.set_root_pose(sapien.Pose(root.p + delta, root.q))


def align_views(env, front_pose):
    """Use the archive's fitted top view and the trial optical centers for rendering."""
    front = np.eye(4)
    front[:3, :3] = front_pose[:, :3] @ OPTICAL.T
    front[:3, 3] = front_pose[:, 3]
    env.world.front.entity.pose = sapien.Pose(front)
    for side, drive in env.drives.items():
        cam = env.world.wrist if side == "right" else env.world.left_wrist
        fit = FIT[side]
        # The old decorative camera would be suspended in the new optical path.
        # Hide only that visual. All physical contact shapes stay in place.
        body = cam.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        body.visibility = 0.0
        gripper = next(link for link in drive.arm.links if link.name == "gripper_link")
        mount = gripper.entity.pose.inv() * cam.entity.pose
        rot = mount.to_transformation_matrix()[:3, :3]
        aim = cv.Rodrigues(np.deg2rad(fit["wrist_delta_optical_rotvec_deg"]))[0]
        local = np.eye(4)
        local[:3, :3] = OPTICAL @ aim @ OPTICAL.T
        local[:3, 3] = rot.T @ np.asarray(fit["wrist_delta_gripper_mm"]) / 1000
        cam.set_local_pose(sapien.Pose(local))
        f = fit["wrist_focal_px"]
        cam.set_focal_lengths(f, f)


def replay(task, episode, variant="seat", render=None):
    """Track the measured arm motion and check the task at every physics tick."""
    env, q, front, _, requests = pairs.ta_episode(task, episode)
    try:
        align(env, q, variant)
        pairs.advance(env, q[0], q[0], 0)
        if render is not None:
            if variant != "seat":
                raise ValueError("The comparison renderer expects the seat trial")
            align_views(env, front)
            render(env, 0)
        peak = np.array([block.bounds()[0][2] for block in env.cubes.values()])
        first = None
        for t in range(1, len(q)):
            # Same drive interpolation as camera_pairs.advance, with a scoring
            # call after each substep for Stack and Sort's continuous dwell rules.
            for j in range(env.substeps):
                for d, a, b, jaw in zip(
                    env.drives.values(), q[t - 1], q[t], requests[t - 1], strict=True
                ):
                    u = a + (b - a) * (j / env.substeps)
                    vel = (b - a) * (env.station.scene.physics_hz / env.substeps)
                    span = d.gripper_max - d.gripper_min
                    u[d.indices[-1]] = (
                        d.gripper_min + span * np.clip(jaw, *d.limits[-1]) / 100
                    )
                    vel[d.indices[-1]] = 0
                    for joint, target, v in zip(
                        d.arm.get_active_joints(), u, vel, strict=True
                    ):
                        joint.set_drive_target(target)
                        joint.set_drive_velocity_target(v)
                env.world.scene.step()
                env.physics_ticks += 1
                _, reason = env.measure_tick()
                if reason == "success" and first is None:
                    first = env.physics_ticks
            peak = np.maximum(
                peak, [block.bounds()[0][2] for block in env.cubes.values()]
            )
            if render is not None:
                render(env, t)
        return {
            "task": task,
            "episode": episode,
            "geometry": variant,
            "peak_mm": (1000 * peak.astype(float)).round(2).tolist(),
            "success_tick": first,
        }
    finally:
        env.close()


def movie():
    """Add the trial to the existing native Lift 0 drive comparison."""
    old = pairs.OUT / "lift-0-drives.mp4"
    if not old.is_file():
        raise FileNotFoundError(f"Generate {old} with scripts.camera_pairs first")
    cap = cv.VideoCapture(str(old))
    try:
        if not cap.isOpened() or (cap.get(3), cap.get(4), cap.get(5)) != (
            1328,
            1178,
            30,
        ):
            raise ValueError("Expected the native two-column comparison at 30 Hz")
        columns = [
            ("TA recording", pairs.REAL),
            ("Current simulation", pairs.SIM),
            ("Calibration trial", pairs.TRIAL),
        ]
        grid = [
            [(f"{name}   /   {view}", color) for name, color in columns]
            for view in ("Top", "Right wrist")
        ]
        sheet = pairs.Sheet(
            "Lift     /     TA episode 0     /     Recorded motion",
            grid,
            "Identical arm recording, jaw requests and initial cube. The trial adjusts arm geometry and both views. No policy inference.",
            int(cap.get(cv.CAP_PROP_FRAME_COUNT)),
        )
        out = pairs.OUT.parent / "ta-alignment"
        out.mkdir(exist_ok=True)
        with pairs.encode(str(out / "lift-comparison"), sheet) as send:

            def render(env, t):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing comparison frame {t}")
                images = env.world.images()
                rows = []
                for idx, role in enumerate(("front", "wrist")):
                    y = 108 + 524 * idx
                    before = [frame[y : y + 480, x : x + 640] for x in (16, 672)]
                    rows.append([*before, images[role][:, :, ::-1]])
                h = 1000 * env.cubes["red"].bounds()[0][2]
                stamp = f"{t / 30:05.2f} s     /     FRAME {t:03d}     /     TRIAL CUBE CLEARANCE {max(h, 0):04.1f} mm"
                send(sheet.frame(rows, t, stamp=stamp))

            print(replay("lift", 0, render=render))
            if cap.grab():
                raise ValueError("Comparison has extra frames")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--video", action="store_true", help="Render the three-way Lift comparison"
    )
    options.add_argument(
        "--suite", action="store_true", help="Check all archived experiment rows"
    )
    args = parser.parse_args()
    if args.video:
        movie()
    elif args.suite:
        with (RECORDS / "ta-replay-validation.csv").open() as stream:
            records = list(csv.DictReader(stream))
        differences = []
        for row in records:
            result = replay(row["task"], int(row["episode"]), row["geometry"])
            if (result["success_tick"] is None) != (row["success_tick"] == ""):
                differences.append(result)
        print(
            f"Checked {len(records)} replays. Changed task outcomes: {len(differences)}"
        )
        if differences:
            raise SystemExit(differences)
    else:
        for item in pairs.TRIALS:
            for variant in ("baseline", "seat"):
                print(replay(*item, variant), flush=True)
