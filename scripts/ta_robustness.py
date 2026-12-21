"""Paired green cube translation stress test on recorded Sort trajectories."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts import replay_ta_fixed as replay
from so101.simulator import fingers


def offsets():
    yield 0.0, 0.0
    for radius in (0.5, 1.0, 2.0):
        for sign in (-1, 1):
            yield sign * radius, 0.0
            yield 0.0, sign * radius


def shifted(row, dx, dy):
    result = row.copy()
    for axis, delta in zip("xy", (dx, dy)):
        key = f"green_{axis}_m"
        result[key] = float(row[key]) + delta / 1000
    return result


def footprint_gap(row):
    """Signed separating-axis margin in mm for upright 30 mm cubes."""
    colors = ("red", "green")
    center = np.array([[float(row[f"{c}_{ax}_m"]) for ax in "xy"] for c in colors])
    yaw = np.array([float(row[f"{c}_yaw_rad"]) for c in colors])
    angles = np.r_[yaw, yaw + np.pi / 2]
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    projected = axes @ (1000 * (center[1] - center[0]))
    gaps = abs(projected) - 15 * np.sum(abs(axes @ axes.T), axis=1)
    j = int(np.argmax(gaps))
    return float(gaps[j]), axes[j] * (1 if projected[j] >= 0 else -1)


def resolve_overlap(row):
    """Move only green along the shortest separating axis, plus 1 µm for rounding."""
    gap, direction = footprint_gap(row)
    if gap >= 0:
        return row.copy()
    return shifted(row, *((.001 - gap) * direction))


def configure_probe(env, probe):
    """Apply one sensitivity test after the standard reset, before playback."""
    if probe in ("standard", "half-step"):
        return
    cube = env.cubes["green"]
    pads = [shape for link in env.jaws_by_arm["left"]
            for shape in link.get_collision_shapes()]
    if probe == "torsion":
        # Model a small patch resisting spin without changing lateral friction.
        for pad in pads:
            pad.patch_radius = 0.003
            pad.min_patch_radius = 0.001
    elif probe == "margin":
        # Change only predictive contact distance. Rest separation stays zero.
        for shape in [cube.shape, *pads]:
            shape.contact_offset = 0.001
    elif probe == "iterations":
        for body in (cube.body, env.drives["left"].arm):
            body.solver_velocity_iterations = 4
    else:
        raise ValueError(probe)


def trial(row, dx, dy, probe="standard", *, separate=False, finger_model="baseline", setup="ta_contact"):
    i = int(row["episode"])
    env = replay.replay_env("sort", i, setup)
    if probe == "half-step":
        # Rebuild before reset so substeps and dwell use the same physical time.
        cfg = env.config
        cfg.setup.scene.physics_hz *= 2
        cfg.arm_settle_steps *= 2
        cfg.cube_settle_steps *= 2
        cfg.min_normal_impulse /= 2
        env = type(env)(cfg)
    try:
        fingers.configure(env, finger_model)
        placement = shifted(row, dx, dy)
        if separate:
            placement = resolve_overlap(placement)
        path, commands = replay.initialize(env, placement)
        configure_probe(env, probe)
        green = env.cubes["green"]
        jaws = env.jaws_by_arm["left"]
        fixed = next(link for link in jaws if link.name == "gripper_link")
        origin = green.pose.p[:2].copy()
        first_touch = first_hold = last_hold = -1
        touch_side = ""
        local = [np.nan] * 3
        shift = np.nan
        peak = 0.
        held_frames = longest = run = 0
        terminal = None
        for t, event in enumerate(replay.replay_frames(env, path, commands), 1):
            names, grip = env.grasp(env.contacts(green), "left")
            if names and first_touch == -1:
                first_touch = t
                touch_side = "both" if len(names) == 2 else "fixed" if fixed.name in names else "moving"
                local = (fixed.entity.pose.inv() * green.pose).p * 1000
            if grip:
                if first_hold == -1:
                    first_hold = t
                    shift = float(np.linalg.norm(green.pose.p[:2] - origin)) * 1000
                last_hold = t
                held_frames += 1
            run = run + 1 if grip else 0
            longest = max(longest, run)
            peak = max(peak, float(green.bounds()[0][2]) * 1000)
            if event:
                terminal = event
        state = env.measure()[0]["objects"]
        return dict(episode=i, dx_mm=dx, dy_mm=dy, radius_mm=max(abs(dx), abs(dy)),
                    success=int(terminal == "success"), terminal=terminal or "end",
                    red_placed=int(state["red"]["placed"]), green_placed=int(state["green"]["placed"]),
                    green_inside=int(state["green"]["inside"]), first_touch=first_touch,
                    touch_side=touch_side, first_hold=first_hold, last_hold=last_hold,
                    held_frames=held_frames, longest_hold=longest, peak_mm=round(peak, 4),
                    pre_grip_mm=round(shift, 4), local_x=local[0], local_y=local[1], local_z=local[2])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=["ta_contact", *replay.WALKTHROUGHS], default="ta_contact")
    parser.add_argument("--out", type=Path, default=Path("runs/ta-robustness"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--finger-model", choices=fingers.MODELS, default="baseline")
    parser.add_argument("--probe", choices=("standard", "margin", "iterations", "torsion", "half-step"), default="standard")
    parser.add_argument("--separate", action="store_true", help="Rerun overlapping starts with corrected centers only")
    parser.add_argument("--episodes", type=int, nargs="+")
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Choose a zero-based shard below --workers")
    if args.finger_model != "baseline":
        args.out = args.out / args.finger_model
    args.out.mkdir(parents=True, exist_ok=True)
    data = {tag: replay.cases("ta_contact", green_fit=tag == "refit") for tag in ("original", "refit")}
    if args.setup in replay.WALKTHROUGHS:
        if args.probe != "standard" or args.finger_model != "baseline" or args.separate:
            parser.error("Walkthrough verification uses the original starts and production contact model")
        args.out = args.out / args.setup
        args.out.mkdir(exist_ok=True)
        data = {"original": replay.cases(args.setup)}
    focus = [23, 64, 28, 68, 43, 7, 94, 21]
    order = args.episodes or focus + [i for i in range(100) if i not in focus]
    if args.probe != "standard":
        data.pop("original")
        args.out = args.out / args.probe
        args.out.mkdir(exist_ok=True)
    if args.separate:
        args.out = args.out / "overlaps"
        args.out.mkdir(exist_ok=True)
    for i in order[args.shard::args.workers]:
        file = args.out / f"sort-{i:03}.csv"
        if file.exists():
            continue
        with file.with_suffix(".tmp").open("w", newline="") as stream:
            writer = None
            for tag, cases in data.items():
                row = cases["sort", i]
                for x, y in offsets():
                    if args.separate and footprint_gap(shifted(row, x, y))[0] >= 0:
                        continue
                    result = dict(profile=tag, **trial(row, x, y, args.probe,
                                                       separate=args.separate, finger_model=args.finger_model, setup=args.setup))
                    if (args.finger_model == "baseline" and not args.separate and args.probe == "standard"
                            and not x and not y and result["success"] != int(row["expected_pass"])):
                        raise RuntimeError(f"Nominal outcome changed for {tag} {i}")
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=result, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(result)
        if writer is not None:
            file.with_suffix(".tmp").replace(file)
        else:
            file.with_suffix(".tmp").unlink()
        print(i, flush=True)


if __name__ == "__main__":
    main()
