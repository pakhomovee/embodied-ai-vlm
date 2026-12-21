"""Run the package's Reset and continuous Lift against one SAPIEN follower. Simulation only."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import replay_lift_control as r
from scripts.check_course_home import JOINTS
from scripts.lift_episode import HI, LO, check_workspace
from scripts.lift_handoff import (
    CourseLiftController,
    calibration_summary,
    compare_course_targets,
    run_after_reset,
    target_digest,
)
from scripts.lift_home import PROFILE, SAVED, classify, validate
from scripts.lift_reset_path import clearance
from scripts.replay_course_lift import Replay

# Read-only hold sample, also logged in mt01-step-yDk3y7 at 16:57.
HOME_SAMPLE = [2242, 1063, 2865, 2849, 2139, 2380]
KEYS = tuple(f"{name}.pos" for name in JOINTS)


class Finished(Exception):
    """Only the simulator can signal episode completion to the course loop."""


def compare_path(states, bias):
    """Compare a completed virtual path with calibration, local Lift bounds and jaw geometry."""
    data = np.asarray(states)
    ticks = np.stack([r.encoders(PROFILE, q) for q in data])
    lo, hi = np.array([(PROFILE[j]["range_min"], PROFILE[j]["range_max"]) for j in JOINTS]).T
    result = {
        "samples": len(data),
        "min_calibration_margin_ticks": np.minimum(ticks - lo, hi - ticks).min(axis=0).tolist(),
        "min": data.astype(float).min(axis=0).round(3).tolist(),
        "max": data.astype(float).max(axis=0).round(3).tolist(),
        "jaw_table_model_mm": clearance(data, bias),
    }
    for step, q in enumerate(data, 1):
        try:
            check_workspace(q)
        except RuntimeError as err:
            result["first_local_rejection"] = [step, str(err)]
            break
    return result


class SimBus:
    def __init__(self):
        self.enabled = set()
        self.disconnected = False

    def enable_torque(self, joint=None):
        if self.disconnected:
            raise RuntimeError("Simulated session already closed")
        self.enabled.update(JOINTS if joint is None else [joint])

    def disconnect(self, *, disable_torque):
        self.disconnected = True
        if disable_torque:
            self.enabled.clear()

    def check_hold(self):
        if self.disconnected or self.enabled != set(JOINTS):
            raise RuntimeError("Lost simulated hold")


class SceneArm:
    """Implement the course follower interface with simulated joints and cameras."""

    def __init__(self, env, camera, video, *, compare=False, clip_lift=False):
        self.env, self.camera, self.video = env, camera, video
        self.bus = SimBus()
        self.running = False
        self.clip_lift = clip_lift
        self.frames = None
        self.target = self.read()
        self.previous_ticks = r.encoders(PROFILE, self.target)
        self.paths = {} if compare else None
        self.summary = {
            "steps": 0,
            "lift_mm": 0.0,
            "grasp": False,
            "reset_steps": 0,
            "physical_commands": 0,
            "first_close": None,
            "jaw_contact": False,
            "joint_order": list(JOINTS),
            "simulated_ticks": {},
        }

    def read(self):
        ticks = r.encoders(PROFILE, self.env.drives["right"].read())
        return r.normalized(PROFILE, ticks)

    def get_observation(self):
        if self.running:
            self.bus.check_hold()
        return dict(zip(KEYS, self.read(), strict=True))

    def record_command(self):
        """Separate changes in the goal from the distance to the simulated encoder."""
        phase = "lift" if self.running else "reset"
        position = self.read()
        if self.paths is not None:
            path = self.paths.setdefault(phase, {"virtual_position": [], "virtual_target": []})
            path["virtual_position"].append(position.copy())
            path["virtual_target"].append(self.target.copy())
        measured = r.encoders(PROFILE, position)
        goal = r.encoders(PROFILE, self.target)
        change = goal - self.previous_ticks
        lead = goal - measured
        lag = self.previous_ticks - measured
        phases = self.summary["simulated_ticks"]
        if phase not in phases:
            phases[phase] = {
                "commands": 0,
                "initial_position": measured.tolist(),
                "first_target_change": change.tolist(),
                "first_target_minus_position": lead.tolist(),
                "arm_changes_over_two": 0,
                "jaw_changes_over_two": 0,
            }
        stats = phases[phase]
        stats["commands"] += 1
        stats["arm_changes_over_two"] += int(np.max(abs(change[:5])) > 2)
        stats["jaw_changes_over_two"] += int(abs(change[5]) > 2)
        for key, delta in (
            ("max_abs_target_change", change),
            ("max_abs_target_minus_position", lead),
            ("max_abs_previous_target_minus_position", lag),
        ):
            stats[key] = np.maximum(stats.get(key, 0), abs(delta)).tolist()
        self.previous_ticks = goal

    def images(self):
        if self.frames is None:
            front = self.env.world.images()["front"]  # Refresh render before the mounted camera.
            self.camera.take_picture()
            wrist = (self.camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
            self.frames = {"front": front, "wrist": r.home.balance(wrist)}
        return self.frames

    def send_action(self, action):
        if self.running:
            self.bus.check_hold()
        if not action or not set(action).issubset(KEYS):
            raise ValueError("Invalid simulated follower command")
        for key, value in action.items():
            self.target[KEYS.index(key)] = value
        if self.bus.enabled != set(JOINTS):
            # The package seeds the current hold goal before enabling the joints.
            if self.bus.enabled or not np.allclose(self.target, self.read(), atol=1e-4):
                raise RuntimeError("Unexpected simulated startup")
            self.previous_ticks = r.encoders(PROFILE, self.target)
            return action
        if self.running and self.clip_lift:
            # Isolate output clipping in the course replay. Leave the policy's
            # internal history, Reset and simulated feedback unchanged.
            bounded = np.clip(self.target, LO, HI)
            changes = np.flatnonzero(bounded != self.target)
            stats = self.summary.setdefault(
                "clipped_lift", {"steps": 0, "joints": dict.fromkeys(JOINTS, 0)}
            )
            if changes.size:
                stats.setdefault("first_step", self.env.steps + 1)
                stats["steps"] += 1
                for j in changes:
                    stats["joints"][JOINTS[j]] += 1
            self.target[:] = bounded
        self.record_command()
        if not self.running:
            self.env.drives["right"].apply(self.target)
            for _ in range(self.env.substeps):
                self.env.world.scene.step()
            self.summary["reset_steps"] += 1
            self.frames = None
            if self.video:
                metrics, _ = self.env.measure()
                self.video.capture(
                    self.images(), {**metrics, "reason": "reset"}, {**self.summary, "phase": " / RESET"}
                )
        else:
            images = self.images()
            _, _, _, _, info = self.env.step(self.target)
            self.summary.update(
                steps=self.env.steps,
                reason=info["reason"],
                grasp=bool(self.summary["grasp"] or info["grasped"]),
                jaw_contact=bool(self.summary["jaw_contact"] or info["contact_jaws"]),
                lift_mm=max(self.summary["lift_mm"], round(1000 * float(info["bottom_height_m"]), 2)),
            )
            if self.video:
                self.video.capture(images, info, {**self.summary, "phase": " / RUN"})
            self.frames = None
        return action


class SceneController(CourseLiftController):
    """Run course home and the original Lift loop on one virtual follower with no device ports."""

    def __init__(self, arm, correction):
        self.arm = arm
        super().__init__(correction, simulation=SimpleNamespace(followers={"right_arm": arm}))

    def open_robots(self, sides, robots, *, normalized=False):
        # No recording-only console_simulation/PyAV dependency or physical ports.
        self.gate.check()
        if normalized or list(sides) != ["right_arm"]:
            raise ValueError("The home scene supports only the right arm in degrees")
        robots["right_arm"] = self.arm

    def camera_samples(self, task):
        frames = self.arm.images()
        stamp = time.monotonic()
        return {key: (stamp, rgb[:, :, ::-1]) for key, rgb in frames.items()}

    def action(self, observation, count):
        q = observation["state"]["right_arm"]
        command = super().action(observation, count)
        if self.policy.policy.close and self.arm.summary["first_close"] is None:
            self.arm.summary["first_close"] = self.arm.env.steps + 1
        if not self.arm.env.steps:
            self.arm.summary["initial_delta"] = np.round(command[0].astype(float) - q, 3).tolist()
        return command

    def send_policy_target(self, side, robot, target):
        super().send_policy_target(side, robot, target)
        if self.arm.env.done:
            raise Finished

    def automatic(self, *, match_sample=False, settle_ticks=None):
        # Simulation only. The physical LeRobot configure() used by execute("run")
        # disables torque. Keep one follower open and use the course loop directly.
        import robot_console as console

        task = console.TASKS["lift"]
        robots = {}
        self.open_robots(task.homes, robots, normalized=False)
        try:
            self.home(task, robots)
            self.arm.bus.check_hold()
            self._finish_reset(match_sample, settle_ticks)
            self.arm.bus.check_hold()
            self.arm.running = True
            run_after_reset(
                self, self.arm, lambda target: self.send_policy_target("right_arm", self.arm, target)
            )
        except Finished:
            self.arm.bus.check_hold()
            if self.arm.env.done and self.arm.summary["steps"] > 0:
                self.arm.summary["continuous_simulated_hold"] = True
                return self.arm.summary
            raise
        finally:
            self.arm.bus.disconnect(disable_torque=True)
        raise RuntimeError("Lift exited without a simulation result")

    def _finish_reset(self, match_sample, settle_ticks):
        # Compare starting the policy immediately against reproducing the measured
        # in-tolerance pose using the same simulated drives, without teleportation.
        if match_sample or settle_ticks is not None:
            import robot_console as console

            if match_sample and settle_ticks is not None:
                raise ValueError("Choose only one simulated settling target")
            q0 = self.arm.read()
            ticks = HOME_SAMPLE if match_sample else settle_ticks
            sample = r.normalized(PROFILE, ticks)
            if not np.array_equal(r.encoders(PROFILE, sample), ticks):
                raise ValueError("Settling target outside calibration")
            if not classify(q0)[0].all() or not classify(sample)[0].all():
                raise RuntimeError("Reference comparison needs two valid reset poses")
            self.arm.summary["settle_ticks"] = list(map(int, ticks))
            n = max(1, int(np.ceil(np.max(np.abs(sample - q0) / console.RESET_STEP))))
            for position in np.linspace(q0, sample, n + 1)[1:]:
                self.send(self.arm, position)
            for _ in range(15):
                self.send(self.arm, sample)
        self.arm.summary["match_sample"] = match_sample
        q = self.arm.read()
        reset, start = classify(q)
        self.arm.summary.update(after_reset=q.round(3).tolist(), reset_matches=int(reset.sum()))
        if not reset.all() or not start.all():
            raise RuntimeError("Virtual arm outside strict Reset")
        print("Simulated reset complete", self.arm.summary["reset_steps"], "travel steps.", flush=True)


def run(
    out,
    *,
    displaced=False,
    fitted=False,
    depth=250,
    match_sample=False,
    ticks=None,
    settle_ticks=None,
    compare=False,
    clip_lift=False,
    print_result=True,
    record_targets=False,
):
    validate()
    if ticks is None:
        ticks = SAVED if displaced else HOME_SAMPLE
    elif displaced or any(
        not PROFILE[name]["range_min"] <= v <= PROFILE[name]["range_max"]
        for name, v in zip(JOINTS, ticks, strict=True)
    ):
        raise ValueError("Expected one starting pose within the home calibration")
    q = r.normalized(PROFILE, ticks)
    bias = r.estimated_angle_difference(PROFILE, ticks, r.read("anchored/fit.json"))
    env = r.LiftEnv()
    env.config.max_steps = 390
    env.capture_images = False
    env.station.arm.right_home_deg = (q[:5] + bias[:5]).tolist()
    env.station.arm.right_open_pct = float(q[5])
    video = None
    try:
        r.home.reset_home(env, {"red": [depth, 2]})
        env.drives["right"] = r.SimulatedReadout(env.drives["right"], bias)
        camera = r.extra_views(env, r.read("anchored/sim-camera.json"))["fitted"]
        if out:
            out.mkdir(parents=True, exist_ok=False)
            video = Replay(env.world.scene, out, depth)
        arm = SceneArm(env, camera, video, compare=compare or record_targets, clip_lift=clip_lift)
        arm.summary.update(simulation=True, input_ticks=ticks, fitted=fitted, red_mm=[depth, 2])
        ctrl = SceneController(arm, bias if fitted else np.zeros(6, dtype=np.float32))
        result = ctrl.automatic(match_sample=match_sample, settle_ticks=settle_ticks)
        if arm.paths is not None:
            result["fitted_angle_offset"] = bias.round(3).tolist()
            if "reset" in arm.paths:
                result["reset_target_sha256"] = target_digest(arm.paths["reset"]["virtual_target"])
            lift = arm.paths["lift"]
            result["lift_target_review"] = calibration_summary(lift["virtual_target"])
            if compare:
                # Optional, retrospective diagnostics for the older local runner.
                result["comparison"] = {
                    phase: {kind: compare_path(path, bias) for kind, path in paths.items()}
                    for phase, paths in arm.paths.items()
                }
                result["lift_target_review"].update(
                    compare_course_targets(lift["virtual_position"], lift["virtual_target"])
                )
        if print_result:
            print(json.dumps(result), flush=True)
        if out:
            (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        try:
            if video:
                video.close()
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New folder for a simulated video and results")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--displaced", action="store_true", help="Use the earlier off-target pose")
    start.add_argument("--ticks", nargs=6, type=int, help="Replay six measured home_right encoder ticks")
    parser.add_argument("--fitted", action="store_true", help="Compare fitted angles inside the simulation")
    parser.add_argument("--compare-path", action="store_true", help="Audit simulated poses after the run")
    parser.add_argument(
        "--clip-lift",
        action="store_true",
        help="Clip only simulated Lift outputs to the local joint bounds",
    )
    settle = parser.add_mutually_exclusive_group()
    settle.add_argument(
        "--match-sample",
        action="store_true",
        help="Settle simulated drives at the measured home after course Reset",
    )
    settle.add_argument(
        "--settle-ticks", nargs=6, type=int, help="Simulate settling at a strict Reset pose"
    )
    parser.add_argument("--depth", type=int, default=250)
    args = parser.parse_args()
    run(
        args.out,
        displaced=args.displaced,
        fitted=args.fitted,
        depth=args.depth,
        match_sample=args.match_sample,
        settle_ticks=args.settle_ticks,
        ticks=args.ticks,
        compare=args.compare_path,
        clip_lift=args.clip_lift,
    )
