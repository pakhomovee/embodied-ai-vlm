"""Compare the home Lift starts, elbow pulse and later readback, offline only."""

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sapien

from scripts.follower_ranges import normalized
from scripts.verify_follower_pose import JOINTS, OUT, SCALE, URDF


def load(name):
    return json.loads((OUT / "manual-check" / f"{name}.json").read_text())


def summarize(trial):
    """Group consecutive samples by the goal echoed by ID 3 during startup."""
    steps = np.asarray(trial["steps"])
    if steps.ndim != 2 or steps.shape[1] != 13 or trial.get("continuation_started"):
        raise ValueError("Expected a startup-only Lift log")
    feedback = trial.get("elbow_feedback")
    if feedback is not None:
        if len(feedback) != len(steps) or not np.array_equal(np.array(feedback)[:, 1], steps[:, 9]):
            raise ValueError("Elbow telemetry does not match the startup samples")
        loads = np.array(feedback)[:, trial["elbow_feedback_columns"].index("load_raw")]
    print("Elbow start", trial["before"][2], "policy target", trial["target"][2])
    boundaries = np.flatnonzero(np.diff(steps[:, 3])) + 1
    for group in np.split(np.arange(len(steps)), boundaries):
        samples = steps[group]
        goal = int(samples[0, 3])
        measured = samples[:, 9].astype(int)
        print(
            f"  goal {goal}   encoder {measured.min()}..{measured.max()}   "
            f"{len(group):3d} samples over {np.ptp(samples[:, 0]):.4f} s",
            "" if feedback is None else f"  median load (raw) {np.median(loads[group]):g}",
        )


def gravity(ticks):
    """Estimate gravity compensation for a freely suspended arm with no payload."""
    # Keep the URDF inertias, with no collision contacts or rendering.
    model = ET.parse(URDF)
    for link in model.findall("link"):
        for element in link.findall("visual") + link.findall("collision"):
            link.remove(element)
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "inertia.urdf"
        model.write(path)
        arm = loader.load(str(path))
    order = [JOINTS.index(j.name) for j in arm.active_joints]
    profile = load("installed-home-right")
    for fit in (None, "lift-adjusted-check", "anchored/fit"):
        q = normalized(profile, ticks)
        if fit:
            q[:5] = (np.array(ticks[:5]) - 2047.5) * SCALE
            q[:4] += load(fit)["joint_bias_from_2047_5_degrees"]
        q[:5] = np.deg2rad(q[:5])
        q[5] = np.interp(q[5], [0, 100], arm.qlimits[order.index(5)])
        arm.qpos = q[order]
        effort = arm.compute_passive_force(gravity=True, coriolis_and_centrifugal=False)
        yield fit or "console", dict(zip((j.name for j in arm.active_joints), effort, strict=True))


def elbow_response(pulse, later):
    """Keep the monitored motion and the later change in position separate."""
    if pulse["motor"] != 3 or not pulse.get("all_torque_off"):
        raise ValueError("Expected the completed elbow check and torque-off verification")
    steps = np.asarray(pulse["steps"])
    if steps.ndim != 2 or steps.shape[1] != 8:
        raise ValueError("Expected time, goal, and six measured positions")
    goal = steps[:, 1].astype(int)
    positions = steps[:, 2:].astype(int)
    elbow = positions[:, 2]
    start = pulse["before"][2]
    at_release = pulse["after"][2]
    rest = later["registers"]["elbow_flex"]
    return {
        "commanded_ticks": int(goal[-1]) - start,
        "measured_ticks": int(elbow[-1]) - start,
        "peak_error_ticks": int(np.max(np.abs(goal - elbow))),
        "other_joint_max_change_ticks": int(
            np.max(np.abs(np.delete(positions - pulse["before"], 2, axis=1)))
        ),
        "first_off_reading": at_release,
        "later_reading": rest["position_ticks"],
        "change_between_readings_deg": round((rest["position_ticks"] - at_release) * SCALE, 2),
        "later_goal": rest["goal"],
        "later_gap_deg": round((rest["position_ticks"] - rest["goal"]) * SCALE, 2),
        "later_torque_enable": rest["torque_enable"],
    }


def main():
    full = load("lift-full-01")
    summarize(load("lift-first-01"))
    summarize(full)
    pulse = load("wrist-pulse-01")
    steps = np.asarray(pulse["steps"])
    start = pulse["before"][3]
    first = np.flatnonzero(steps[:, 5] != start)[0]
    print("Wrist-only test, first measured movement at goal offset (ticks)", int(steps[first, 1] - start))
    print("Elbow-only test and separate resting snapshot")
    print(json.dumps(elbow_response(load("elbow-pulse-02"), load("elbow-rest-01")), indent=2))
    print("Modeled gravity compensation at full Lift start, N m")
    for name, effort in gravity(full["before"]):
        elbow, wrist = effort["elbow_flex"], effort["wrist_flex"]
        print(f"  {name:20s}   elbow {elbow:.4f}   wrist {wrist:.4f}   ratio {abs(elbow / wrist):.2f}")


if __name__ == "__main__":
    main()
