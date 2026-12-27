"""Track 1 routines. No access to simulated object state."""

from itertools import chain

import numpy as np
from .grasp import (
    ACQUIRE_RADIUS_M,
    PickupController,
    PickupTrack,
    refine_target,
    execute_grasp,
    OPEN_RAD,
    PINCH_POINT,
)
from .vision import COLORS, contours, estimates

STAGING_EDGE_M = 0.028
STAGING_CLEARANCE_M = 0.055
STAGING_RELEASE_M = 0.015
REGRASP_DRIFT_M = 0.010
LIFT_RECENTER_MARGIN_M = 0.020
SORT_LOADED_TOLERANCE_DEG = 4.0
# The SO-101's lower arm can hit the shoulder on a close angled descent.
# These radii include a margin over the simulated limits at each grasp tilt.
STAGING_MIN_REACH_M = {45: 0.22, 55: 0.25, 65: 0.27}


class MotionStalled(RuntimeError):
    """A commanded grasp or placement motion failed to settle."""


class TargetUnavailable(RuntimeError):
    """The cube could not be localized or had no reachable transfer plan."""


def locate(io, color, zone, *, allow_outside=False):
    low, high = np.array(io.geometry["zones"][zone])
    view = io.view("front")
    candidates = list(estimates(view, color))
    fits = [
        p
        for p in candidates
        if np.all(p[:2] >= low) and np.all(p[:2] <= high)
    ]
    if allow_outside and not fits and len(candidates) == 1:
        fits = candidates
    if allow_outside and not candidates:
        # Use a coarse front-camera center only as a prior for wrist confirmation.
        blobs = list(contours(view, color, opening=False))
        if len(blobs) == 1:
            blob = blobs[0]
            center = view.at_cube_height((blob.min(axis=0) + blob.max(axis=0)) / 2)
            if np.isfinite(center).all():
                fits = [np.r_[center, 0.0]]
    if len(fits) != 1:
        raise TargetUnavailable(f"Expected one {color} cube in {zone}, found {len(fits)}")
    print(color, fits[0])
    return PickupTrack(color, color, fits[0], front_view=view)


def lock(arm, track, mode):
    kind, target = refine_target(arm, track, mode)
    if target is None:
        raise TargetUnavailable("Wrist could not confirm " + track.color)
    return kind, target


def shoulder_turn(source, destination):
    return np.arctan2(destination[1], destination[0]) - np.arctan2(source[1], source[0])


def placement(arm, plan, source, destination, height, *, low_release=False):
    # Preserve the grasp relative to the cube as the shoulder turns.
    a, b = source[:3, 3], arm.target_in_base([*destination, 0])[:3, 3]
    angle = shoulder_turn(a, b)
    # Solve a Cartesian transfer so the cube targets the destination center.
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    end = arm.ik.forward_kinematics(np.rad2deg(plan.approach[-1]))
    contact = end[:3, :3] @ PINCH_POINT + end[:3, 3]
    drop = b + turn @ (contact - a) + [0, 0, height + 0.003]
    advance, closing = turn @ end[:3, 2], turn @ end[:3, 0]
    seed = plan.lift[-1]
    path = []
    shallow = height == 0 and not low_release
    if low_release:
        offsets = np.linspace(0.072, STAGING_RELEASE_M - 0.003, 8)
    elif shallow:
        # Keep Sort's descent shallow to stay clear of the shoulder.
        offsets = (0.072, 0.0645, 0.057)
    else:
        offsets = np.linspace(0.072 - height, 0, 7)
    for index, z in enumerate(offsets):
        goal = arm.pose_goal(drop + [0, 0, z], advance, closing, seed, 10)
        if goal is None:
            # A far stack can be reachable just below the high transfer pose.
            # Skip at most the first 14 mm of descent while above the base cube.
            if height > 0 and not path and index < 2:
                continue
            if shallow and path:
                break
            return None
        seed = goal
        path.append(seed)
    return path


def direct_plan(arm, source, destination, height, *, lift_center=None, front_view=None):
    neighbors = arm.nearby_cubes(source, front_view) if front_view is not None else ()
    for plan in arm.plans(source, "safe", lift_center=lift_center, neighbors=neighbors):
        if destination is None:
            return plan, None
        path = placement(arm, plan, source, destination, height)
        if path is not None:
            if height == 0:
                # The loaded wrist can lag on Sort's first lift waypoint.
                plan.lift_tolerance_deg = SORT_LOADED_TOLERANCE_DEG
            return plan, path
    return None


def staging_plan(arm, track, source, destination, height, *, plans=None):
    view = arm.io.view("front")
    occupied = [
        view.at_cube_height((contour.min(axis=0) + contour.max(axis=0)) / 2)
        for color in COLORS
        if color != track.color
        for contour in contours(view, color)
    ]
    low, high = np.array(arm.io.geometry["zones"]["middle"])
    grid = np.linspace(low + STAGING_EDGE_M, high - STAGING_EDGE_M, 9)
    candidates = []
    for x in grid[:, 0]:
        for y in grid[:, 1]:
            point = np.array([x, y])
            if any(np.linalg.norm(point - p) < STAGING_CLEARANCE_M for p in occupied):
                continue
            target = arm.target_in_base([x, y, 0])[:3, 3]
            candidates.append((np.linalg.norm(target[:2]), point, target))
    candidates.sort(key=lambda item: item[0])
    source_radius = np.linalg.norm(source[:2, 3])
    if plans is None:
        angled = sorted(
            arm.plans(source, "unsafe"),
            key=lambda plan: source_radius < STAGING_MIN_REACH_M[plan.tilt],
        )
        neighbors = arm.nearby_cubes(source, view)
        plans = chain(angled, arm.plans(source, "safe", neighbors=neighbors))
    fallback = None
    for plan in plans:
        # Stay near the inner end of the angled reach to leave room for a
        # vertical regrasp, which has a shorter maximum reach.
        for radius, point, target in candidates:
            if radius < STAGING_MIN_REACH_M.get(plan.tilt, 0.0):
                continue
            yaw = track.estimate[2] + shoulder_turn(source[:3, 3], target)
            staged = np.r_[point, yaw]
            path = placement(arm, plan, source, point, 0, low_release=True)
            if path is None:
                continue
            regrasp = direct_plan(arm, arm.target_in_base(staged), destination, height)
            if regrasp is None:
                continue
            selection = plan, path, staged
            # Prefer a spot that still allows regrasp after outward slip.
            outward = arm.root[:2, :2] @ target[:2] / radius
            drifted = staged + np.r_[REGRASP_DRIFT_M * outward, 0]
            if next(arm.plans(arm.target_in_base(drifted), "safe"), None) is not None:
                return selection
            if fallback is None:
                fallback = selection
            break
    if fallback is not None:
        return fallback
    raise TargetUnavailable("No reachable staging and regrasp route for placement")


def steep_side_transfer(arm, track, source, destination, height, *, lift_center=None):
    """Choose the steepest side grasp with a complete route."""
    for plan in arm.plans(source, "unsafe", steep_first=True, lift_center=lift_center):
        if destination is None:
            return plan, None, None
        target = arm.target_in_base([*destination, 0])[:3, 3]
        if np.linalg.norm(target[:2]) >= STAGING_MIN_REACH_M[plan.tilt]:
            path = placement(arm, plan, source, destination, height, low_release=height == 0)
            if path is not None:
                return plan, path, None
        try:
            return staging_plan(arm, track, source, destination, height, plans=[plan])
        except TargetUnavailable:
            continue
    raise TargetUnavailable("No steep side grasp with a direct or regrasp route")


def pick(arm, plan, kind):
    error = execute_grasp(arm, plan, kind)
    if error:
        raise MotionStalled(error)


def place(arm, path, *, shallow=False):
    # Allow for wrist lag under load at the high transfer waypoint.
    transfer_tolerance = SORT_LOADED_TOLERANCE_DEG if shallow else 1.5
    if arm.recover_motion and not shallow:
        transfer_tolerance = 2.5
    if not arm.follow(path[:1], tolerance_deg=transfer_tolerance, step_rad=0.002, attempts=3):
        raise MotionStalled("Placement stalled")
    if not shallow and not arm.follow(path[1:], tolerance_deg=1.5, step_rad=0.002, attempts=3):
        raise MotionStalled("Placement stalled")
    if shallow:
        for index, goal in enumerate(path[1:], start=1):
            if arm.move(goal, tolerance_deg=1.5, step_rad=0.002):
                continue
            print("  Sort descent did not settle; returning to the last settled height")
            recovery_tolerance = transfer_tolerance if index == 1 else 1.5
            if not arm.move(path[index - 1], tolerance_deg=recovery_tolerance, step_rad=0.002):
                raise RuntimeError("Sort descent recovery stalled")
            path = path[:index]
            break
    arm.set_jaw(OPEN_RAD)
    if len(path) > 1 and not arm.follow(path[-2::-1], tolerance_deg=2):
        raise MotionStalled("Retreat stalled")


def transfer(arm, track, mode, destination=None, height=0, *, base=None):
    kind, source = lock(arm, track, mode)
    lift_center = None
    if destination is None:
        square_xy = np.mean(arm.io.geometry["zones"][arm.side], axis=0)
        square = arm.target_in_base([*square_xy, 0])[:3, 3]
        if np.linalg.norm(source[:2, 3]) > np.linalg.norm(square[:2]) + LIFT_RECENTER_MARGIN_M:
            lift_center = square
    direct = None
    if kind == "safe" or mode == "auto":
        direct = direct_plan(
            arm, source, destination, height, lift_center=lift_center, front_view=track.front_view
        )
    if direct is None and destination is None and mode == "auto":
        # Lift has no placement target. Prefer a centered lift, then lift in place.
        centers = (lift_center, None) if lift_center is not None else (None,)
        for center in centers:
            plan = next(arm.plans(source, "unsafe", steep_first=True, lift_center=center), None)
            if plan is not None:
                print(f"  direct angled lift {plan.tilt} deg, recenter={center is not None}")
                pick(arm, plan, "unsafe")
                return
        raise TargetUnavailable("No direct vertical or angled lift found")
    if direct is None and mode != "safe":
        if mode == "steep_side":
            try:
                plan, path, staged = steep_side_transfer(
                    arm, track, source, destination, height, lift_center=lift_center
                )
            except TargetUnavailable:
                direct = direct_plan(
                    arm, source, destination, height, lift_center=lift_center,
                    front_view=track.front_view,
                )
                if direct is not None:
                    plan, path = direct
                    print("  using top-down backup")
                    pick(arm, plan, "safe")
                    if path is not None:
                        place(arm, path, shallow=height == 0)
                    return
                plan, path, staged = staging_plan(
                    arm, track, source, destination, height,
                    plans=arm.plans(source, "safe"),
                )
            if staged is None:
                print(f"  direct side {'lift' if path is None else 'placement'}")
                pick(arm, plan, "unsafe")
                if path is not None:
                    place(arm, path)
                return
        else:
            plan, path, staged = staging_plan(arm, track, source, destination, height)
        radius = np.linalg.norm(arm.target_in_base(staged)[:2, 3])
        print(f"  staging in middle at {staged[:2].round(3)} m, radius {radius:.3f} m")
        pick(arm, plan, "safe" if plan.tilt == 0 else "unsafe")
        place(arm, path)

        if base is not None:
            # A side approach can shift the nearby stack base.
            base = locate(arm.io, base.color, arm.side, allow_outside=arm.retry > 0)
            lock(arm, base, "auto")
            destination = base.estimate[:2]
        view = arm.io.view("front")
        observed = min(
            estimates(view, track.color),
            key=lambda p: np.linalg.norm(p[:2] - staged[:2]),
            default=staged,
        )
        # The arm can occlude the front view. Use the planned pose as a
        # search prior in that case and require a fresh wrist confirmation.
        prior = staged
        if np.linalg.norm(observed[:2] - staged[:2]) <= ACQUIRE_RADIUS_M:
            prior = observed
        staged_track = PickupTrack(track.color, track.label, prior)
        _, source = lock(arm, staged_track, "safe")
        direct = direct_plan(arm, source, destination, height, front_view=view)
    if direct is not None:
        plan, path = direct
        pick(arm, plan, "safe")
        if path is not None:
            place(arm, path, shallow=height == 0)
        return
    raise TargetUnavailable("No reachable grasp and placement path")


def run(io, task, color, mode, *, arm=None):
    if arm is None:
        arm = PickupController(io, "right")
    allow_outside = arm.retry > 0
    if task == "lift":
        transfer(arm, locate(io, "red", "right", allow_outside=allow_outside), mode)
    elif task == "stack":
        red = locate(io, "red", "right", allow_outside=allow_outside)
        base = locate(io, "green", "right", allow_outside=allow_outside)
        lock(arm, base, "auto")
        transfer(arm, red, mode, base.estimate[:2], 0.029, base=base)
    elif task == "sort":
        other = "green" if color == "red" else "red"
        targets = [(arm, color), (PickupController(io, "left"), other)]
        for active, cube_color in targets:
            center = np.mean(io.geometry["zones"][active.side], axis=0)
            start = active.joints_now()
            try:
                transfer(active, locate(io, cube_color, "middle"), mode, center)
            except TargetUnavailable as exc:
                print(f"{cube_color}: first attempt failed: {exc}")
                # A failed scan or regrasp can leave this arm over the middle.
                if np.max(abs(active.joints_now() - start)) > np.deg2rad(2):
                    if not active.move(start, tolerance_deg=2):
                        raise RuntimeError("Could not clear the middle for the other arm")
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
