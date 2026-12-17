"""Track 1 routines. No access to simulated object state."""

import numpy as np
from grasp import (
    PickupController,
    PickupTrack,
    refine_target,
    execute_grasp,
    OPEN_RAD,
    PINCH_POINT,
)
from vision import estimates


class TargetUnavailable(RuntimeError):
    """The cube could not be localized or had no reachable transfer plan."""


def locate(io, color, zone):
    low, high = np.array(io.geometry["zones"][zone])
    fits = [
        p
        for p in estimates(io.view("front"), color)
        if np.all(p[:2] >= low) and np.all(p[:2] <= high)
    ]
    if len(fits) != 1:
        raise TargetUnavailable(f"Expected one {color} cube in {zone}, found {len(fits)}")
    print(color, fits[0])
    return PickupTrack(color, color, fits[0])


def lock(arm, track, mode):
    kind, target = refine_target(arm, track, mode)
    if target is None:
        raise TargetUnavailable("Wrist could not confirm " + track.color)
    return kind, target


def placement(arm, plan, source, destination, height):
    # Preserve the grasp relative to the cube as the shoulder turns.
    a = source[:3, 3]
    b = arm.target_in_base([*destination, 0])[:3, 3]
    angle = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    # Solve a Cartesian transfer so the cube targets the destination center.
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    end = arm.ik.forward_kinematics(np.rad2deg(plan.approach[-1]))
    contact = end[:3, :3] @ PINCH_POINT + end[:3, 3]
    drop = b + turn @ (contact - a) + [0, 0, height + 0.003]
    advance, closing = turn @ end[:3, 2], turn @ end[:3, 0]
    seed = plan.lift[-1]
    path = []
    # Sort releases at carry height to avoid arm self-contact during descent.
    offsets = (0.072,) if height == 0 else np.linspace(0.072 - height, 0, 7)
    for z in offsets:
        seed = arm.pose_goal(drop + [0, 0, z], advance, closing, seed, 10)
        if seed is None:
            return None
        path.append(seed)
    return path


def transfer(arm, track, mode, destination=None, height=0):
    kind, source = lock(arm, track, mode)
    for plan in arm.plans(source, kind):
        if destination is not None:
            path = placement(arm, plan, source, destination, height)
            if path is None:
                continue
        print(
            "pick",
            np.rad2deg(plan.approach[-1]),
            "place",
            np.rad2deg(path[-1]) if destination is not None else None,
        )
        error = execute_grasp(arm, plan, kind)
        if error:
            raise RuntimeError(error)
        if destination is None:
            return
        if not arm.follow(path, tolerance_deg=1.5, step_rad=0.002, attempts=3):
            raise RuntimeError("Placement stalled")
        arm.set_jaw(OPEN_RAD)
        if len(path) > 1 and not arm.follow(path[-2::-1], tolerance_deg=2):
            raise RuntimeError("Retreat stalled")
        return
    raise TargetUnavailable("No reachable grasp and placement path")


def run(io, task, color, mode):
    arm = PickupController(io, "right")
    if task == "lift":
        transfer(arm, locate(io, "red", "right"), mode)
    elif task == "stack":
        red = locate(io, "red", "right")
        base = locate(io, "green", "right")
        lock(arm, base, "auto")
        transfer(arm, red, mode, base.estimate[:2], 0.030)
    elif task == "sort":
        other = "green" if color == "red" else "red"
        targets = [(arm, color), (PickupController(io, "left"), other)]
        for active, cube_color in targets:
            center = np.mean(io.geometry["zones"][active.side], axis=0)
            try:
                transfer(active, locate(io, cube_color, "middle"), mode, center)
            except TargetUnavailable as exc:
                print(f"{cube_color}: first attempt failed: {exc}")
        for active, cube_color in targets:
            try:
                locate(io, cube_color, active.side)
                print(f"{cube_color}: confirmed in {active.side} zone")
                continue
            except TargetUnavailable:
                print(f"{cube_color}: not confirmed in destination; retrying")
            center = np.mean(io.geometry["zones"][active.side], axis=0)
            transfer(active, locate(io, cube_color, "middle"), mode, center)
            locate(io, cube_color, active.side)
    else:
        raise ValueError(task)
