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


def locate(io, color, zone):
    low, high = np.array(io.geometry["zones"][zone])
    fits = [
        p
        for p in estimates(io.view("front"), color)
        if np.all(p[:2] >= low) and np.all(p[:2] <= high)
    ]
    if len(fits) != 1:
        raise RuntimeError(f"Expected one {color} cube in {zone}, found {len(fits)}")
    print(color, fits[0])
    return PickupTrack(color, color, fits[0])


def lock(arm, track, mode):
    kind, target = refine_target(arm, track, mode)
    if target is None:
        raise RuntimeError("Wrist could not confirm " + track.color)
    return kind, target


def placement(arm, plan, source, destination, height):
    # Preserve the grasp relative to the cube as the shoulder turns.
    a = source[:3, 3]
    b = arm.target_in_base([*destination, 0])[:3, 3]
    angle = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    if height == 0:
        # Turn at constant reach, release over the clear outer zone.
        low, high = np.array(arm.io.geometry["zones"][arm.side])
        landing = arm.root[:2, 3] + b[:2] * np.linalg.norm(a[:2]) / np.linalg.norm(
            b[:2]
        )
        path = np.array([plan.lift[-1]])
        path[:, 0] -= angle
        if (np.all((low + 0.025 < landing) & (landing < high - 0.025))
                and np.all(path >= arm.limits[0]) and np.all(path <= arm.limits[1])):
            return path
        # A shoulder sweep keeps the pickup radius fixed, which often misses
        # the destination zone. Solve a full Cartesian transfer instead.
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    end = arm.ik.forward_kinematics(np.rad2deg(plan.approach[-1]))
    contact = end[:3, :3] @ PINCH_POINT + end[:3, 3]
    drop = b + turn @ (contact - a) + [0, 0, height + 0.003]
    advance, closing = turn @ end[:3, 2], turn @ end[:3, 0]
    seed = plan.lift[-1]
    path = []
    for z in np.linspace(0.072 - height, 0, 7):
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
        if not arm.follow(path, tolerance_deg=1.5, step_rad=0.002):
            raise RuntimeError("Placement stalled")
        arm.set_jaw(OPEN_RAD)
        if len(path) > 1 and not arm.follow(path[-2::-1], tolerance_deg=2):
            raise RuntimeError("Retreat stalled")
        return
    raise RuntimeError("No reachable grasp and placement path")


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
        targets = [
            (arm, locate(io, color, "middle")),
            (PickupController(io, "left"), locate(io, other, "middle")),
        ]
        for active, track in targets:
            center = np.mean(io.geometry["zones"][active.side], axis=0)
            transfer(active, track, mode, center)
    else:
        raise ValueError(task)
