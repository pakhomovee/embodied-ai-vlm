"""Compare recorded and sustained grip requests during the first MT-06 Lift attempt.

Offline SAPIEN only. No cameras, serial ports or command sender.
"""

import argparse
import csv
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.mt01_grasp_alignment import initial_center
from scripts.mt01_grasp_study import read_session
from scripts.mt06_course_policy import _module, verify_release


def first_close(s):
    used = s.logits.ravel()[:len(s.times)]
    if s.stride != 5 or s.ensemble_seed is None or not np.any(used > 0):
        raise ValueError("Expected an MT-06 Lift with a delivered CLOSE decision")
    return int(np.flatnonzero(used > 0)[0])


def arm_reference(s, hz, count):
    """Match measured angles at read times with linear interpolation and velocity targets."""
    t = np.arange(round(s.times[count, 0] * hz)) / hz
    angles = np.array([np.interp(t, s.times[:, 0], col) for col in (s.angles + s.offset).T]).T
    return np.deg2rad(angles[:, :5])


def play(env, s, count, mode, path, shift):
    """Follow arm readings or replay sent arm goals. Alter only jaw drive requests."""
    import sapien

    drive = env.drives["right"]
    hz = env.station.scene.physics_hz
    start = first_close(s)
    ticks = np.rint(s.times[:count] * hz).astype(int)
    if path not in ("readings", "targets") or mode not in ("sent", "hold"):
        raise ValueError("Invalid arm path or jaw replay mode")
    if ticks[0, 1] != 0 or np.any(ticks[1:, 0] <= ticks[:-1, 1]):
        raise ValueError("Clock cannot resolve separate commands at this physics rate")
    ref = arm_reference(s, hz, count)
    vel = np.diff(ref, axis=0, append=ref[-1:]) * hz
    scene = env.world.scene
    cube = env.cubes["red"]
    pose = cube.body.entity.pose
    cube.body.entity.pose = sapien.Pose(pose.p + np.r_[shift, 0] / 1000, pose.q)
    goal = s.angles[0] + s.offset
    drive.arm.set_qpos(drive.model_angles(goal)[np.argsort(drive.indices)])
    drive.arm.set_qvel(np.zeros(6))
    for j in drive.joints:
        j.set_drive_velocity_target(0.0)
    grip = _module("gripper").BinaryGripper()
    peak = 0.0
    touch = table = both = None
    consecutive = longest = 0
    gap = 100.0
    err = []
    i = 0
    for tick in range(len(ref)):
        if i < count and tick == max(0, ticks[i, 0]):
            sensed = drive.read()
            if start - 10 <= i <= start + 18:
                err.append(sensed[:5] - s.offset[:5] - s.angles[i, :5])
                gap = min(gap, float(sensed[-1]))
        if i < count and tick == ticks[i, 1]:
            cmd = s.targets[i] + s.offset
            if mode == "hold" and i >= start:
                cmd[5] = grip.target(goal[5], sensed[5], close=True, step=i)
            if path == "targets":
                drive.apply(cmd)
            else:
                drive.joints[-1].set_drive_target(drive.model_angles(cmd)[5])
            goal = cmd
            i += 1
        if path == "readings":
            for j, a, v in zip(drive.joints[:5], ref[tick], vel[tick], strict=True):
                j.set_drive_target(a)
                j.set_drive_velocity_target(v)
        scene.step()
        m, _ = env.measure_tick()
        if table is None:
            for c in scene.get_contacts():
                if env.table_body in c.bodies and any(b in env.jaws for b in c.bodies):
                    if any(p.separation <= 1e-5 or env.loaded(p) for p in c.points):
                        table = i
        if touch is None and m["contact_jaws"]:
            touch = i
        if both is None and m["grasped"]:
            both = i
        consecutive = consecutive + 1 if m["grasped"] else 0
        longest = max(consecutive, longest)
        peak = max(peak, 1000 * m["bottom_height_m"])
    if i != count or not err:
        raise ValueError("Replay window does not cover the expected commands")
    return dict(
        path=path, jaw=mode, dx=shift[0], dy=shift[1], first_contact=touch,
        first_grasp=both, first_table=table, longest_grasp_ms=round(1000 * longest / hz),
        peak_mm=round(peak, 2), min_jaw_pct=round(gap, 2),
        tracking_rmse_deg=round(float(np.sqrt(np.mean(np.square(err)))), 3),
    )


def run(log, output, split=False):
    from scripts import mt01_home_scene as home
    from so101.simulator.lift_env import LiftEnv

    verify_release()
    session = read_session(log, include_errors=True)
    center = initial_center(session)
    start = first_close(session)
    count = min(start + 60, len(session.times) - 1)
    if center is None or session.targets is None or count <= start:
        raise ValueError("Need a clear initial front observation, targets and post-close readings")
    env = LiftEnv()
    env.capture_images = False
    q0 = session.angles[0] + session.offset
    env.station.arm.right_home_deg = q0[:5].tolist()
    env.station.arm.right_open_pct = float(q0[-1])
    print(log, center, start + 1, count, flush=True)
    try:
        with patch.object(home, "_add_follower", partial(home._add_follower, split_fixed_jaw=split)):
            home.reset_home(env, {"red": center.tolist()})
        physics = env.world.scene.physx_system
        state = physics.pack()
        with output.open("x") as stream:
            writer = None
            for path in ("readings", "targets"):
                # Last placement parks the cube well away from the first approach.
                for shift in [(0, 0), (-5, 0), (5, 0), (0, -5), (0, 5), (200, 0)]:
                    for mode in ("sent", "hold"):
                        physics.unpack(state)
                        row = play(env, session, count, mode, path, shift)
                        row["split_fixed_jaw"] = split
                        if writer is None:
                            writer = csv.DictWriter(stream, row)
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        if shift == (0, 0):
                            print(row, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", action="store_true", help="Separate the fingertip collider from its carrier")
    args = parser.parse_args()
    run(args.log, args.output, args.split)
