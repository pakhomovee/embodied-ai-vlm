"""Offline comparison of the original and physical profiles against the Home Copy pilot."""

import argparse
import itertools
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import (
    CONFIG,
    EDGE,
    PHYSICAL,
    REFINED,
    WRIST_MOUNT,
    HomeCopy,
)

from .home_copy_replay import OUT, TAKES, read, replay
from .home_copy_validate import final_yaw

CORNERS = np.array(list(itertools.product([-EDGE / 2, EDGE / 2], repeat=3)))
MOUNT = np.asarray(WRIST_MOUNT)


def intervals(t, mask):
    """Ignore isolated contact chatter shorter than 250 ms."""
    ids = np.flatnonzero(mask)
    return [
        (float(t[a[0]]), float(t[a[-1]]))
        for a in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
        if len(a) and t[a[-1]] - t[a[0]] >= 0.25
    ]


def hull_center(points):
    m = cv.moments(cv.convexHull(np.float32(points)))
    if m["m00"] < 1:
        return np.array([np.nan, np.nan])
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def wrist_cube(image, color):
    hue, sat, val = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    select = {
        "red": (hue < 12) | (hue > 166),
        "green": (hue > 38) & (hue < 99),
        "yellow": (hue >= 12) & (hue <= 38),
        "blue": (hue >= 99) & (hue < 145),
    }[color]
    mask = select & (sat > 70) & (val > 13)
    contours, _ = cv.findContours(
        mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    c = max(contours, key=cv.contourArea)
    if cv.contourArea(c) < 2500:
        return None
    return hull_center(c)


def project(sim):
    holder = next(l for l in sim.arm.links if l.name == "gripper_link")
    base = holder.entity_pose.to_transformation_matrix().astype(float)
    base[:3, 3] *= 1000
    cam = base @ sim.wrist_mount
    block = sim.cubes[0].pose.to_transformation_matrix()
    pts = CORNERS @ block[:3, :3].T + block[:3, 3] * 1000
    xyz = (pts - cam[:3, 3]) @ cam[:3, :3]
    if np.min(xyz[:, 2]) < 18:
        return np.full(2, np.nan)
    uv, _ = cv.projectPoints(
        xyz,
        np.zeros(3),
        np.zeros(3),
        np.array(sim.cfg["wrist_K"]),
        np.array(sim.cfg["wrist_D"]),
    )
    return hull_center(uv)


def wrist_pixels(folder, color, bouts, lag=0.0):
    times = [
        r["t"]
        for r in map(json.loads, (folder / "frames.jsonl").read_text().splitlines())
        if r["camera"] == "wrist"
    ]
    cap = cv.VideoCapture(str(folder / "wrist.mp4"))
    found = {}
    total = {"wrist": 0, "approach": 0, "release": 0}
    try:
        for i, t in enumerate(times):
            if not cap.grab():
                raise OSError(folder)
            t -= lag
            if any(lo + 0.25 < t < hi - 0.25 for lo, hi in bouts) and i % 3 == 0:
                phase = "wrist"
            elif bouts[0][0] - 0.5 < t < bouts[0][0]:
                phase = "approach"
            elif bouts[-1][1] < t < bouts[-1][1] + 0.5:
                phase = "release"
            else:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise OSError(folder)
            total[phase] += 1
            xy = wrist_cube(im, color)
            if xy is not None:
                found[round(t * HomeCopy.hz)] = (phase, xy)
    finally:
        cap.release()
    return found, total


def contact_state(sim):
    """Return the two finger contacts and ground support at one physics tick."""
    fingers = set()
    for contact in sim.scene.get_contacts():
        names = {body.entity.name for body in contact.bodies}
        if sim.cubes[0].name in names and any(
            np.linalg.norm(p.impulse) > 0 for p in contact.points
        ):
            fingers.update(names)
    return (
        "gripper_link" in fingers,
        "moving_jaw_so101_v1_link" in fingers,
        "laminate" in fingers,
    )


def measured_tcp(config, joints):
    """Reference under the same kinematics. Never sets state in the replay."""
    fk = HomeCopy([], config=config, visuals=False)
    link = next(l for l in fk.arm.links if l.name == "gripper_frame_link")
    xyz = []
    for q in joints:
        fk.arm.set_qpos(np.pad(fk.angles(q), (0, fk.arm.dof - 6)))
        xyz.append(link.entity_pose.p * 1000)
    return np.stack(xyz)


def landing_metrics(blocks, contacts, end):
    """Distinguish a drop from a later nudge after withdrawing the fingers.

    The support impulse may vanish when a sleeping block stays on the table.
    Find the first 100 ms at rest after ground contact, with no finger impulse.
    The clock starts at the last tick of sustained two-sided contact.
    """
    blocks = np.asarray(blocks, float)
    contacts = np.asarray(contacts, bool)
    touch = contacts[:, :2].any(axis=1)
    grounded = np.flatnonzero(contacts[end:, 2])
    result = {}
    if not len(grounded):
        return result
    first = end + int(grounded[0])
    result["ground_delay_ms"] = 1000 * (first - end) / HomeCopy.hz
    ticks = round(HomeCopy.hz * 0.1)
    for i in range(first, len(blocks) - ticks):
        window = slice(i, i + ticks + 1)
        if touch[window].any():
            continue
        pos = blocks[window, :3, 3]
        if np.linalg.norm(pos - pos[0], axis=1).max() > 0.00015:
            continue
        rot = blocks[window, :3, :3]
        cos = ((rot @ rot[0].T).trace(axis1=1, axis2=2) - 1) / 2
        if cos.min() < np.cos(np.deg2rad(0.3)):
            continue

        def change(a, b):
            yaw = np.degrees(np.arctan2(blocks[[a, b], 1, 0], blocks[[a, b], 0, 0]))
            shift = np.linalg.norm(blocks[a, :2, 3] - blocks[b, :2, 3])
            return float(shift * 1000), float((yaw[1] - yaw[0] + 45) % 90 - 45)

        result["settled_s"] = i / HomeCopy.hz
        result["landing_mm"], result["landing_deg"] = change(end, i)
        result["after_landing_mm"], result["after_landing_deg"] = change(i, -1)
        result["landing_xy_mm"] = (1000 * blocks[i, :2, 3]).tolist()
        result["landing_yaw_deg"] = float(
            np.degrees(np.arctan2(blocks[i, 1, 0], blocks[i, 0, 0])) % 90
        )
        # Merge gaps up to 20 ms for the same finger to suppress chatter.
        later = []
        for j, name in enumerate(("fixed", "moving")):
            ids = np.flatnonzero(contacts[i:, j]) + i
            for run in np.split(
                ids, np.flatnonzero(np.diff(ids) > round(0.02 * HomeCopy.hz)) + 1
            ):
                if len(run):
                    later.append(
                        {
                            "finger": name,
                            "start_s": float(run[0] / HomeCopy.hz),
                            "end_s": float(run[-1] / HomeCopy.hz),
                        }
                    )
        result["later_contacts"] = sorted(later, key=lambda v: v["start_s"])
        break
    return result


def motion_metrics(tcp, blocks, contacts, bouts):
    """Drift in the gripper frame and the lowest corner at release.

    Use the longest measured hold, ignoring closure and opening. The initial
    orientation cancels in the relative rotation, including any face symmetry.
    The corner height is for the enclosing box, before edge rounding.
    """
    blocks, tcp = np.asarray(blocks, float), np.asarray(tcp, float)
    t = np.arange(len(blocks)) / HomeCopy.hz
    pinch = np.asarray(contacts, bool)[:, :2].all(axis=1)
    lo, hi = max(bouts, key=lambda b: b[1] - b[0])
    keep = (t > lo + 0.3) & (t < hi - 0.3)
    if not keep.any() or not np.any(pinch):
        return {}
    hand = tcp[keep]
    rot = hand[:, :3, :3].transpose(0, 2, 1)
    rel = rot @ blocks[keep, :3, :3]
    shift = rot @ (blocks[keep, :3, 3:] - hand[:, :3, 3:])
    dist = np.linalg.norm(shift - shift[0], axis=1).ravel() * 1000
    cos = ((rel @ rel[0].T).trace(axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(cos.clip(-1, 1)))
    supported = intervals(t, pinch)
    if not supported:
        return {}
    end = round(supported[-1][1] * HomeCopy.hz)
    block = blocks[end]
    gap = 1000 * block[2, 3] - EDGE / 2 * np.abs(block[2, :3]).sum()
    yaw = np.degrees(np.arctan2(block[1, 0], block[0, 0]))
    after = blocks[-1]
    final_yaw = np.degrees(np.arctan2(after[1, 0], after[0, 0]))
    return {
        **landing_metrics(blocks, contacts, end),
        "hold_translation_p95_mm": float(np.percentile(dist, 95)),
        "hold_rotation_p95_deg": float(np.percentile(angles, 95)),
        "release_gap_mm": float(gap),
        "release_to_end_mm": float(1000 * np.linalg.norm(after[:2, 3] - block[:2, 3])),
        "release_to_end_deg": float((final_yaw - yaw + 45) % 90 - 45),
    }


def measure(label, config, measured, bouts, pixels, *, outline=False, refined=False):
    real_tcp = measured_tcp(config, measured[:, 1:])
    blocks = []
    tcp = []
    contacts = []
    centers = {"wrist": [], "approach": [], "release": []}
    states = []

    def sample(sim, t):
        link = next(l for l in sim.arm.links if l.name == "gripper_frame_link")
        tcp.append(link.entity_pose.to_transformation_matrix())
        if sim.cubes:
            blocks.append(sim.cubes[0].pose.to_transformation_matrix())
            contacts.append(contact_state(sim))
            if sim.tick in pixels:
                phase, xy = pixels[sim.tick]
                centers[phase].append(project(sim) - xy)

    r = replay(
        label,
        config,
        sample=sample,
        trace=states,
        visuals=False,
        outline=outline,
        score_outline=refined,
    )
    idx = np.ceil(measured[:, 0] * HomeCopy.hz).astype(int)
    err = np.abs(states[0] - measured[:, 1:])
    dist = np.linalg.norm(np.asarray(tcp)[idx, :3, 3] * 1000 - real_tcp, axis=1)
    r.update(
        arm_deg=float(err[:, :5].mean()),
        jaw_pp=float(err[:, 5].mean()),
        tcp_mm=float(dist.mean()),
        tcp_p95_mm=float(np.percentile(dist, 95)),
        p95=np.percentile(err, 95, axis=0).tolist(),
    )
    if bouts:
        r.update(motion_metrics(tcp, blocks, contacts, bouts))
        pinch = np.asarray(contacts, bool)[:, :2].all(axis=1)
        t = measured[:, 0]
        closed = np.logical_or.reduce(
            [(t > a + 0.25) & (t < b - 0.25) for a, b in bouts]
        )
        r["grip_pp"] = float(err[closed, 5].mean())
        r["pinch"] = intervals(np.arange(len(pinch)) / HomeCopy.hz, pinch)
        if len(r["pinch"]) == len(bouts):
            r["event_ms"] = (1000 * (np.array(r["pinch"]) - bouts)).round(2).tolist()
        for phase, offsets in centers.items():
            if not offsets:
                continue
            e = np.linalg.norm(offsets, axis=1)
            r[phase + "_projected"] = int(np.isfinite(e).sum())
            if np.isfinite(e).any():
                r[phase + "_px"] = float(np.nanmean(e))
                r[phase + "_p95_px"] = float(np.nanpercentile(e, 95))
    return r


def audit(label, *, refined=False, legacy_init=False):
    folder, meta, _, y = read(label)
    lag = REFINED["wrist_lag_s"] if refined else 0.0
    outline = refined and not legacy_init
    bouts = []
    pixels = {}
    result = {"take": label, "samples": len(y)}
    if meta["trial"]["color"]:
        # Jaw proxy only. Exclude a jaw already closed at the start of a recording.
        bouts = [(a, b) for a, b in intervals(y[:, 0], y[:, -1] < 18) if a > y[0, 0]]
        pixels, total = wrist_pixels(folder, meta["trial"]["color"], bouts, lag)
        result.update(
            closed=bouts,
            detected={p: sum(k == p for k, _ in pixels.values()) for p in total},
            frames=total,
            wrist_lag_s=lag,
            outline_initialization=outline,
        )
    profiles = [("original", CONFIG), ("physical", PHYSICAL)]
    if refined:
        profiles = [("physical", PHYSICAL), ("refined", REFINED)]
    for key, config in profiles:
        r = measure(label, config, y, bouts, pixels, outline=outline, refined=refined)
        if bouts:
            result["estimated_yaw"] = (
                r["estimated_real_yaw_deg"] if refined else final_yaw(label, meta)
            )
            r["yaw_error_deg"] = abs(
                (r["yaw_deg"] - result["estimated_yaw"] + 45) % 90 - 45
            )
        result[key] = r
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="*", default=list(TAKES))
    parser.add_argument(
        "--perturb",
        action="store_true",
        help="Check sensitivity to initial position and yaw",
    )
    parser.add_argument(
        "--refined",
        action="store_true",
        help="Compare physical to refined using a shared camera measurement",
    )
    parser.add_argument(
        "--legacy-init",
        action="store_true",
        help="Use centroid initialization with --refined for both profiles",
    )
    args = parser.parse_args()
    if args.legacy_init and not args.refined:
        parser.error("--legacy-init requires --refined")
    prefix = "refined-" if args.refined else ""
    if args.legacy_init:
        prefix += "legacy-"
    outline = args.refined and not args.legacy_init
    OUT.mkdir(exist_ok=True, parents=True)
    for label in args.takes:
        if args.perturb:
            if label == "1":
                continue
            tests = []
            for delta in [
                (2, 0, 0),
                (-2, 0, 0),
                (0, 2, 0),
                (0, -2, 0),
                (0, 0, 4),
                (0, 0, -4),
            ]:
                r = replay(
                    label,
                    REFINED if args.refined else PHYSICAL,
                    perturb=delta,
                    visuals=False,
                    outline=outline,
                    score_outline=args.refined,
                )
                tests.append(
                    {
                        "delta": delta,
                        "peak_mm": r["peak_lift_mm"],
                        "end_mm": r["end_difference_mm"],
                    }
                )
            (OUT / f"{prefix}perturb-{label}.json").write_text(
                json.dumps(tests, indent=2) + "\n"
            )
            print(label, tests, flush=True)
            continue
        row = audit(label, refined=args.refined, legacy_init=args.legacy_init)
        (OUT / f"{prefix}audit-{label}.json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        print(
            label,
            [
                (
                    k,
                    round(row[k]["arm_deg"], 3),
                    round(row[k]["tcp_mm"], 3),
                    row[k].get("end_difference_mm"),
                )
                for k in (
                    ("physical", "refined")
                    if args.refined
                    else ("original", "physical")
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
