"""Offline comparison of MT-01 home and checkpoint-native control using SAPIEN."""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from scripts import mt01_home_scene as home
from scripts.check_home_lift import D, estimated_angle_difference, normalized
from scripts.finetune_mt01_wrist import adapted
from scripts.lift_episode import CONTROL_HZ, HORIZON_S, MAX_LEAD, STRIDE, JointTargetLimit, LiftControl
from scripts.lift_handoff import encoders
from scripts.measure_follower import JOINTS
from scripts.mt01_wrist_rollout import MODEL, decoder, extra_views, history, load_model, resized
from scripts.replay_pickup import SimulatedReadout
from scripts.try_home_lift import ADAPTER, LIFT_START, target
from so101.simulator.lift_env import LiftEnv


def read(name):
    return json.loads((D / name).read_text())


def simulation_reference(profile, reset_ticks):
    """Use calibrated course Reset unless given another measured pose in its band."""
    from scripts.lift_home import classify, validate

    validate()
    ticks = LIFT_START if reset_ticks is None else np.asarray(reset_ticks)
    if ticks.shape != (6,) or not np.issubdtype(ticks.dtype, np.integer):
        raise ValueError("Expected six integer ticks for the simulated Reset")
    state = normalized(profile, ticks)
    if not np.array_equal(encoders(profile, state), ticks) or not classify(state)[0].all():
        raise ValueError("Expected a calibrated strict course Reset for the simulation")
    return ticks.copy()


class ClippedReplay(LiftControl):
    """Test continuing with clipped steps in SAPIEN only, retaining the workspace check."""

    def __init__(self, *args, margin=0, clip_policy=False):
        super().__init__(*args)
        if not isinstance(margin, int) or not 0 <= margin <= MAX_LEAD:
            raise ValueError("Invalid simulation clip margin")
        self.arm_min += margin
        self.arm_max -= margin
        if np.any((self.start[:5] < self.arm_min) | (self.start[:5] > self.arm_max)):
            raise ValueError("Simulation start outside clip margin")
        self.last_clip = None
        self.clip_policy = clip_policy
        self.target_clips = np.zeros(5, dtype=int)
        self.streak = 0
        self.stats = {
            "clip_margin": margin,
            "clipped_steps": 0,
            "clipped_by_joint": dict.fromkeys(JOINTS, 0),
            "longest_clip_streak": 0,
            "other_motion_while_clipped": 0,
        }

    def arm_target_ticks(self, angles):
        desired = super().arm_target_ticks(angles)
        if not self.clip_policy:
            return desired
        bounded = np.clip(desired, self.arm_min, self.arm_max)
        self.target_clips += bounded != desired
        return bounded

    def limit_step(self, requested):
        try:
            return super().limit_step(requested)
        except JointTargetLimit as limit:
            self.last_clip = (limit.requested, limit.limited)
            return limit.limited

    def advance(self, actual, proposal, step):
        previous = self.goal
        self.last_clip = None
        new = super().advance(actual, proposal, step)
        if self.last_clip is None:
            self.streak = 0
            return new
        requested, limited = self.last_clip
        mask = requested != limited
        stats = self.stats
        self.streak += 1
        stats["clipped_steps"] += 1
        stats["longest_clip_streak"] = max(stats["longest_clip_streak"], self.streak)
        stats["last_clip_step"] = step + 1
        stats["other_motion_while_clipped"] += int(np.any((new != previous) & ~mask))
        for j in np.flatnonzero(mask):
            stats["clipped_by_joint"][JOINTS[j]] += 1
        if stats["clipped_steps"] == 1:
            stats["first_clip"] = {
                "step": step + 1,
                "actual": actual.tolist(),
                "previous": previous.tolist(),
                "policy": proposal.round(4).tolist(),
                "requested": requested.tolist(),
                "limited": limited.tolist(),
            }
        return new


@torch.inference_mode()
def simulate(
    policy,
    grip,
    profile,
    xy,
    *,
    native,
    aligned,
    reset_ticks=None,
    update_every=STRIDE,
    clip_margin=None,
    clip_policy=False,
    course_duration=False,
):
    """Same simulated start and images, two action limiters and two angle conventions."""
    if not isinstance(update_every, int) or not 1 <= update_every <= 30:
        raise ValueError("Prediction horizon must fit the 30-step MT-01 chunk")
    if native and clip_margin is not None:
        raise ValueError("Step clipping is a comparison for the home controller only")
    if clip_policy and clip_margin is None:
        raise ValueError("Target clipping requires step clipping")
    reference = simulation_reference(profile, reset_ticks)
    state = normalized(profile, reference)
    bias = estimated_angle_difference(profile, reference, read("anchored/fit.json"))
    correction = bias if aligned else np.zeros(6)
    from robot_console import TASK_RUN_SECONDS

    env = LiftEnv()
    env.config.max_steps = int(CONTROL_HZ * (TASK_RUN_SECONDS if course_duration else HORIZON_S))
    env.capture_images = False
    env.station.arm.right_home_deg = (state[:5] + bias[:5]).tolist()
    env.station.arm.right_open_pct = float(state[5])
    result = {
        "physical_commands": 0,
        "reference_ticks": reference.tolist(),
        "update_every": update_every,
        "red_xy_mm": xy,
        "controller": "native_sim" if native else "home_clipped" if clip_margin is not None else "home",
        "policy_angles": "fitted" if aligned else "console",
        "steps": 0,
        "max_steps": env.config.max_steps,
        "policy_calls": 0,
        "grasped": False,
        "jaw_contact": False,
        "peak_mm": 0.0,
        "first_close_step": None,
        "arm_steps_over_two_ticks": 0,
        "jaw_steps_over_two_ticks": 0,
        "max_command_step_ticks": [0] * 6,
    }
    spec = json.loads((MODEL / "config.json").read_text())
    assert spec["control_hz"] == CONTROL_HZ and spec["stride"] == STRIDE
    lo, hi, slew = [np.array(spec["targets"][key]) for key in ("lower", "upper", "slew")]
    try:
        home.reset_home(env, {"red": xy})
        env.drives["right"] = SimulatedReadout(env.drives["right"], bias)
        obs = env.observe()
        camera = extra_views(env, read("anchored/sim-camera.json"))["fitted"]
        images, states = deque(maxlen=4), deque(maxlen=4)
        control = None
        close = False
        while not env.done:
            step = env.steps
            ticks = encoders(profile, obs["state"]["right_arm"])
            q = normalized(profile, ticks)
            if step == 0:
                start = ticks.copy()
                result["settled"] = start.tolist()
                previous = q.copy()
                last_goal = start.copy()
            if step % update_every == 0:
                front = env.world.images()["front"]
                camera.take_picture()
                wrist = (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
                images.append(np.stack([resized(front), resized(home.balance(wrist))]))
                states.append(np.array([*(q + correction), close], dtype=np.float32))
                pred = (
                    policy(
                        torch.from_numpy(history(images)[None]),
                        torch.from_numpy(history(states)[None, :, None, :]),
                        torch.tensor([0]),
                    )[0][0, :, 0]
                    .numpy()
                    .astype(float)
                )
                pred[:, :5] -= correction[:5]
                result["policy_calls"] += 1
                if step == 0 and not native:
                    result.update(holds=0, peak_lag=0)
                    try:
                        from scripts.lift_home import require_course_reset

                        require_course_reset(ticks)
                        first = target(
                            ticks,
                            q,
                            pred,
                            grip,
                            profile["gripper"]["range_max"] - profile["gripper"]["range_min"],
                            full=True,
                        )
                    except RuntimeError as err:
                        result.update(reason=str(err))
                        break
                    if clip_margin is not None:
                        control = ClippedReplay(
                            grip, profile, ticks, first, margin=clip_margin, clip_policy=clip_policy
                        )
                    else:
                        control = LiftControl(grip, profile, ticks, first)
                    result["screened_goal"] = first.tolist()
            proposal = pred[step % update_every].copy()
            if native:
                # The reference evaluator runs in simulation only. It never writes to a motor.
                close = bool(proposal[5] > 0)
                proposal[5] = grip.target(previous[5], q[5], close=close, step=step)
                action = np.clip(np.clip(proposal, previous - slew, previous + slew), lo, hi)
                previous = action
            else:
                try:
                    phase = "observation"
                    lag = control.observe(ticks, step / CONTROL_HZ)
                    result["peak_lag"] = max(result["peak_lag"], int(lag.max()))
                    result["holds"] += int(lag.max() >= MAX_LEAD)
                    phase = "proposed step"
                    new = control.advance(ticks, proposal, step)
                except RuntimeError as err:
                    result.update(
                        reason=str(err),
                        rejected=phase,
                        goal=control.goal.tolist(),
                        actual=ticks.tolist(),
                    )
                    break
                close = control.close
                action = normalized(profile, new)
            if close and result["first_close_step"] is None:
                result["first_close_step"] = step
            applied = encoders(profile, action)
            result["peak_wrist_flex_deg"] = max(
                result.get("peak_wrist_flex_deg", float(q[3])), round(float(action[3]), 3)
            )
            delta = abs(applied - last_goal)
            result["arm_steps_over_two_ticks"] += int(delta[:5].max() > 2)
            result["jaw_steps_over_two_ticks"] += int(delta[5] > 2)
            result["max_command_step_ticks"] = np.maximum(result["max_command_step_ticks"], delta).tolist()
            last_goal = applied
            obs, _, _, _, info = env.step(action)
            result.update(
                steps=env.steps,
                reason=info["reason"],
                elbow_tracked=bool(result.get("elbow_tracked") or ticks[2] <= start[2] - 10),
                grasped=result["grasped"] or bool(info["grasped"]),
                jaw_contact=result["jaw_contact"] or bool(info["contact_jaws"]),
                peak_mm=max(result["peak_mm"], round(1000 * float(info["bottom_height_m"]), 2)),
            )
        result["final_ticks"] = encoders(profile, obs["state"]["right_arm"]).tolist()
        if isinstance(control, ClippedReplay):
            result.update(control.stats)
            if control.clip_policy:
                result["target_clips"] = dict(zip(JOINTS[:5], control.target_clips.tolist(), strict=True))
    finally:
        env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reset-ticks", type=int, nargs=6, help="Compare the simulated course Reset pose")
    parser.add_argument(
        "--compare-clipping",
        action="store_true",
        help="Compare rejected and clipped steps on the same simulated feedback controller",
    )
    parser.add_argument(
        "--clip-margin",
        type=int,
        nargs="+",
        choices=range(MAX_LEAD + 1),
        help="Inward margins in encoder ticks for the simulation comparison",
    )
    parser.add_argument(
        "--clip-policy",
        action="store_true",
        help="Also clip the absolute arm targets before coordinated rate limiting",
    )
    parser.add_argument(
        "--course-duration",
        action="store_true",
        help="Use the course time budget in simulated seconds only",
    )
    args = parser.parse_args()
    if (args.clip_margin or args.clip_policy) and not args.compare_clipping:
        parser.error("--clip-margin and --clip-policy require --compare-clipping")
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    profile = read("installed-home-right.json")
    policy = adapted(load_model(MODEL), ADAPTER)
    if args.reset_ticks is None:
        capture = read("pickup-02.json")
        red = np.median([p["cubes"]["red"]["table_mm"] for p in capture["pairs"]], axis=0)
        offsets = [(0, 0), (8, -3), (-8, 3)]
    else:
        red = np.array([250, 2])
        offsets = [(0, 0)]
    variants = [(False, None)]
    if args.compare_clipping:
        variants.extend((False, margin) for margin in args.clip_margin or [0])
    else:
        variants.append((True, None))
    with args.out.open("x") as stream:
        for delta in offsets:
            for aligned in (False, True):
                for native, margin in variants:
                    row = simulate(
                        policy,
                        decoder(MODEL)(),
                        profile,
                        (red + delta).tolist(),
                        native=native,
                        clip_margin=margin,
                        clip_policy=margin is not None and args.clip_policy,
                        course_duration=args.course_duration,
                        aligned=aligned,
                        reset_ticks=args.reset_ticks,
                    )
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(row, flush=True)


if __name__ == "__main__":
    main()
