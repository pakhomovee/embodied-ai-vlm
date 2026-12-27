"""Offline comparison of the original and physical profiles against the Home Copy pilot."""

import argparse
import itertools
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import CONFIG, EDGE, PHYSICAL, ROOT, HomeCopy

from .home_copy_replay import OUT, TAKES, read, replay
from .home_copy_validate import final_yaw

CORNERS = np.array(list(itertools.product([-EDGE / 2, EDGE / 2], repeat=3)))
MOUNT = np.array(
    json.loads((ROOT / "configs/mt01_home_wrist.json").read_text())["gripper_from_opencv_camera_mm"]
)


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
    contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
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
    cam = base @ MOUNT
    block = sim.cubes[0].pose.to_transformation_matrix()
    pts = CORNERS @ block[:3, :3].T + block[:3, 3] * 1000
    xyz = (pts - cam[:3, 3]) @ cam[:3, :3]
    if np.min(xyz[:, 2]) < 18:
        return np.full(2, np.nan)
    uv, _ = cv.projectPoints(
        xyz,
        np.zeros(3),
        np.zeros(3),
        np.array(CONFIG["wrist_K"]),
        np.array(CONFIG["wrist_D"]),
    )
    return hull_center(uv)


def wrist_pixels(folder, color, bouts):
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


def pinched(sim):
    fingers = set()
    for contact in sim.scene.get_contacts():
        names = {body.entity.name for body in contact.bodies}
        if sim.cubes[0].name in names and any(
            np.linalg.norm(p.impulse) > 0 for p in contact.points
        ):
            fingers.update(names)
    return {"moving_jaw_so101_v1_link", "gripper_link"} <= fingers


def measure(label, config, real_tcp, measured, bouts, pixels):
    tcp = []
    pinch = []
    centers = {"wrist": [], "approach": [], "release": []}
    states = []

    def sample(sim, t):
        link = next(l for l in sim.arm.links if l.name == "gripper_frame_link")
        tcp.append(link.entity_pose.p * 1000)
        if sim.cubes:
            pinch.append(pinched(sim))
            if sim.tick in pixels:
                phase, xy = pixels[sim.tick]
                centers[phase].append(project(sim) - xy)

    r = replay(label, config, sample=sample, trace=states, visuals=False)
    idx = np.ceil(measured[:, 0] * HomeCopy.hz).astype(int)
    err = np.abs(states[0] - measured[:, 1:])
    dist = np.linalg.norm(np.asarray(tcp)[idx] - real_tcp, axis=1)
    r.update(
        arm_deg=float(err[:, :5].mean()),
        jaw_pp=float(err[:, 5].mean()),
        tcp_mm=float(dist.mean()),
        tcp_p95_mm=float(np.percentile(dist, 95)),
        p95=np.percentile(err, 95, axis=0).tolist(),
    )
    if bouts:
        t = measured[:, 0]
        closed = np.logical_or.reduce([(t > a + 0.25) & (t < b - 0.25) for a, b in bouts])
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


def audit(label):
    folder, meta, _, y = read(label)
    # Separate read-only kinematic reference. Never touches the replay scene.
    fk = HomeCopy([], visuals=False)
    link = next(l for l in fk.arm.links if l.name == "gripper_frame_link")
    xyz = []
    for q in y[:, 1:]:
        fk.arm.set_qpos(fk.angles(q))
        xyz.append(link.entity_pose.p * 1000)
    real_tcp = np.stack(xyz)
    del link, fk
    bouts = []
    pixels = {}
    result = {"take": label, "samples": len(y)}
    if meta["trial"]["color"]:
        # Jaw proxy only. Exclude a jaw already closed at the start of a recording.
        bouts = [(a, b) for a, b in intervals(y[:, 0], y[:, -1] < 18) if a > y[0, 0]]
        pixels, total = wrist_pixels(folder, meta["trial"]["color"], bouts)
        result.update(
            closed=bouts,
            detected={p: sum(k == p for k, _ in pixels.values()) for p in total},
            frames=total,
            estimated_yaw=final_yaw(label, meta),
        )
    for key, config in [("original", CONFIG), ("physical", PHYSICAL)]:
        r = measure(label, config, real_tcp, y, bouts, pixels)
        if bouts:
            r["yaw_error_deg"] = abs((r["yaw_deg"] - result["estimated_yaw"] + 45) % 90 - 45)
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
    args = parser.parse_args()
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
                r = replay(label, PHYSICAL, perturb=delta, visuals=False)
                tests.append(
                    {
                        "delta": delta,
                        "peak_mm": r["peak_lift_mm"],
                        "end_mm": r["end_difference_mm"],
                    }
                )
            (OUT / f"perturb-{label}.json").write_text(json.dumps(tests, indent=2) + "\n")
            print(label, tests, flush=True)
            continue
        row = audit(label)
        (OUT / f"audit-{label}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        print(
            label,
            [
                (
                    k,
                    round(row[k]["arm_deg"], 3),
                    round(row[k]["tcp_mm"], 3),
                    row[k].get("end_difference_mm"),
                )
                for k in ("original", "physical")
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
