"""Paired offline home Lift trials with recorded TA timing and a common measured Reset."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import mt01_course_policy as mt01, mt06_course_policy as mt06
from scripts import mt01_grasp_study as study, replay_lift_control as sim
from scripts.mt01_grasp_alignment import initial_center
from scripts.mt06_wrist import training_view


def from_reset(log, n):
    session = study.read_session(log)
    if session.stride != 5 or session.command_ages is None or len(session.times) < n:
        raise ValueError("Use a five-action home Lift log with timestamps for the requested commands")
    resets = [row for line in log.read_text().splitlines()
              if (row := json.loads(line))["event"] == "mt01_reset_result"]
    q = np.array(resets[-1]["policy"])
    angles = session.angles[:n].copy()
    angles[0] = q - session.offset
    return replace(session, times=session.times[:n], angles=angles,
                   command_ages=session.command_ages[:n], ages=session.command_ages[:n:5]), q


def trial(session, q, xy, mode, seed, plan_ms=None, *, policy=None):
    original_reset = sim.home.reset_home

    def place(env, centers):
        # Settle the table and cube first. Set the virtual arm immediately before
        # observation 1 so the physics warm-up cannot change the measured pose.
        original_reset(env, centers)
        drive = env.drives["right"]
        joints = drive.arm.qpos.copy()
        joints[drive.indices] = np.deg2rad(q)
        joints[drive.indices[-1]] = drive.gripper_min + (drive.gripper_max - drive.gripper_min) * q[5] / 100
        drive.arm.set_qpos(joints)
        drive.arm.set_qvel(np.zeros_like(joints))
        drive.apply(q)
        return env.observe()

    with patch("serial.Serial", side_effect=AssertionError("offline")), patch.object(sim.home, "reset_home", place):
        if policy is None:
            policy = (mt01.DummyPolicy(mt01.DummyPolicyConfig()) if mode == "mt01" else
                      mt06.DummyPolicy(mt06.DummyPolicyConfig(), episode_seed=seed))
        view = training_view(json.loads(study.LENS.read_text())) if mode in ("mt06", "virtual") else None
        result = study.replay(session, xy, "recorded" if plan_ms is None else "steady",
                              mode not in ("native", "virtual"), plane_mm=110, plan_ms=plan_ms,
                              policy_source=policy, target_view=view, render_training_view=mode == "virtual")
    if mode != "mt01":
        result.update(seed=seed, members=policy.model.choices[0])
    return dict(policy=mode, start=q.tolist(), commands=policy.step, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modes", nargs="+", choices=("mt01", "native", "projected", "mt06", "virtual"),
                        default=["mt01", "mt06"])
    parser.add_argument("--seed", type=int, default=mt06.EPISODE_SEED)
    parser.add_argument("--commands", type=int, default=135)
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument("--plan-ms", type=float)
    clock.add_argument("--synchronized", action="store_true", help="Use 30 Hz, with zero frame age")
    args = parser.parse_args()
    session, q = from_reset(args.log, args.commands)
    if args.synchronized:
        ticks = np.arange(len(session.times)) / 30
        session = replace(session, times=np.column_stack((ticks, ticks)),
                          ages=np.zeros_like(session.ages),
                          command_ages=np.zeros_like(session.command_ages))
    points = [initial_center(session).round(1).tolist(), [250, 2], [269.1, -15.4],
              [261.4, -15.1], [283, -40], [315.6, 33.1], [248, 0]]
    with args.output.open("x") as stream:
        for xy in points:
            for mode in args.modes:
                row = trial(session, q, xy, mode, args.seed, args.plan_ms)
                if args.synchronized:
                    row["clock"] = "synchronized"
                print(json.dumps(row), file=stream, flush=True)
                print(xy, mode, row["outcome"], row["first_close"], row["table_contact"], flush=True)


if __name__ == "__main__":
    main()
