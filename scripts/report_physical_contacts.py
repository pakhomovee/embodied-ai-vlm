"""Compare two complete, paired command replays against real contact evidence.

Each attempted transfer counts once, including a missed pickup. A jaw plateau
supported by wrist color is a contact proxy. Camera measurements use only the
original overhead frames. Neither is a force sensor or 3D motion capture.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.report_motor_tracking import MANIFEST, TASKS, write

EVENTS = MANIFEST.with_name("ta-jaw-events.csv")
PROFILES = ("response", "tracking", "physical")
MIN_MATCH = 5


def annotation(event, n):
    """Convert inclusive source frames to a half-open interval after reset."""
    if not event["jaw_start"] or float(event["wrist_presence_fraction"] or 0) < 0.75:
        return None
    lo, hi = int(event["jaw_start"]) - 1, int(event["last_plateau_sample"])
    if not 0 <= lo < hi <= n:
        raise ValueError("Jaw interval is outside the recording")
    return lo, hi, bool(int(event["end_censored"]))


def contiguous(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )


def compare_hold(held, ann):
    """Compare the full sampled mask. Time only sustained overlapping spans."""
    spans = contiguous(held)
    result = {
        "annotated": int(ann is not None),
        "simulated_spans": len(spans),
        "sustained": int(any(b - a >= MIN_MATCH for a, b in spans)),
        "matched": None,
        "overlap": None,
        "observed_start": None,
        "observed_end": None,
        "censored": None,
        "simulated_start": None,
        "simulated_end": None,
        "onset_frames": None,
        "release_frames": None,
        "onset_abs_frames": None,
        "release_abs_frames": None,
    }
    if ann is None:
        return result
    lo, hi, censored = ann
    count = int(held[lo:hi].sum())
    result.update(
        observed_start=lo + 1,
        observed_end=hi,
        censored=int(censored),
        overlap=count / (hi - lo + int(held.sum()) - count),
        matched=0,
    )
    intersection = lambda pair: min(hi, pair[1]) - max(lo, pair[0])
    best = max(spans, key=intersection, default=None)
    if best is not None and intersection(best) >= MIN_MATCH:
        a, b = best
        result.update(
            matched=1,
            simulated_start=int(a) + 1,
            simulated_end=int(b),
            onset_frames=int(a) - lo,
            onset_abs_frames=abs(int(a) - lo),
        )
        if not censored:
            result.update(
                release_frames=int(b) - hi, release_abs_frames=abs(int(b) - hi)
            )
    return result


def camera_check(xyz_m, obs, eye, ann, sort):
    """Use fixed sample numbers. Never fit a time shift or condition on a simulated pickup."""
    if len(obs) != len(xyz_m) + 1 or obs.shape[1:] != (6,):
        raise ValueError(
            "Camera and command traces have different lengths or dimensions"
        )
    center = obs[:, :2]
    area, short, long, fill = obs[:, 2:].T
    visible = (
        (area >= 740)
        & (area < 2850)
        & (short >= 25)
        & (short < 56)
        & (long < 68)
        & (fill > 0.66)
    )
    valid = visible[1:]
    real = center[1:]
    cube = xyz_m.astype(float) * 1000
    pred = eye[:2] + (cube[:, :2] - eye[:2]) * (15.0 - eye[2]) / (cube[:, 2:] - eye[2])
    out = {
        "visible_samples": int(valid.sum()),
        "moving_samples": 0,
        "start_mm": None,
        "motion_mm": None,
        "carry_mm": None,
        "final_mm": None,
        "real_travel_mm": None,
        "sim_travel_mm": None,
        "release_vector_mm": None,
    }
    if visible[:10].sum() >= 4:
        origin = np.median(center[:10][visible[:10]], axis=0)
        start = pred[:3].mean(0)
        travel = real - origin
        moving = valid & (np.linalg.norm(travel, axis=1) > 8)
        err = np.linalg.norm((pred - start) - travel, axis=1)
        out.update(
            start_mm=np.linalg.norm(start - origin), moving_samples=int(moving.sum())
        )
        if moving.sum() >= 5:
            out["motion_mm"] = err[moving].mean()
        if ann:
            a, b, _ = ann
            samples = err[a:b][valid[a:b]]
            if len(samples) >= 5:
                out["carry_mm"] = samples.mean()
    if not sort or valid[-10:].sum() < 4:
        return out
    # Only the observed endpoint must be stationary. A still-moving simulated
    # cube or a missing transfer remains in the error statistic.
    final = real[-10:][valid[-10:]]
    finish = np.median(final, axis=0)
    if np.percentile(np.linalg.norm(final - finish, axis=1), 90) >= 3:
        return out
    sim_finish = np.median(pred[-10:][valid[-10:]], axis=0)
    out["final_mm"] = np.linalg.norm(sim_finish - finish)
    if not ann or ann[2]:
        return out
    last = ann[1] - 1
    if len(valid) - last < 12:
        return out
    ids = np.arange(max(ann[0], last - 6), last)
    ids = ids[valid[ids]][-4:]
    if len(ids) >= 3:
        delta = finish - np.median(real[ids], axis=0)
        sim_delta = sim_finish - np.median(pred[ids], axis=0)
        out.update(
            real_travel_mm=np.linalg.norm(delta),
            sim_travel_mm=np.linalg.norm(sim_delta),
            release_vector_mm=np.linalg.norm(delta - sim_delta),
        )
    return out


def impulse_check(trace, color, side):
    """PhysX normal impulse and solver separation, for diagnostics only."""
    if "normal_impulse_ns" not in trace:
        return {
            "peak_jaw_impulse_mns": None,
            "penetration_mm": None,
            "peak_cube_speed_m_s": None,
        }
    index = list(trace["cube_names"]).index(color)
    channels = list(trace["partners"])
    jaws = [channels.index(f"{side}_{j}") for j in ("fixed", "moving")]
    impulse = trace["normal_impulse_ns"][:, :, index, :][:, :, jaws]
    depth = trace["penetration_mm"][:, :, index, :]
    speed = np.linalg.norm(trace["cube_linear_m_s"][:, index], axis=-1)
    return {
        "peak_jaw_impulse_mns": 1000.0 * float(impulse.max()),
        "penetration_mm": float(depth.max()),
        "peak_cube_speed_m_s": float(speed.max()),
    }


def evaluate(root, images, split, profiles):
    with EVENTS.open(newline="") as f:
        labels = {
            (r["task"], int(r["episode"]), r["side"]): r for r in csv.DictReader(f)
        }
    manifest = json.loads(MANIFEST.read_text())
    for task in TASKS:
        for ep in manifest[task][split]:
            if images:
                with np.load(images / f"{task}-{ep}.npz") as data:
                    obs, eye = data["obs"], data["eye"]
            paths = [
                root / "traces" / f"{task}-{ep}-{profile}.npz" for profile in profiles
            ]
            with np.load(paths[0]) as first, np.load(paths[1]) as second:
                for field in ("initial", "command", "measured", "near"):
                    np.testing.assert_array_equal(
                        first[field], second[field], err_msg=f"{task} {ep} {field}"
                    )
                for i, side in enumerate(
                    ("left", "right") if task == "sort" else ("right",)
                ):
                    color = "red" if side == "right" else "green"
                    j = int(color == "green")
                    label = labels[task, ep, side]
                    if label["object_color"] != color:
                        raise ValueError(f"Unexpected jaw label for {task} {ep} {side}")
                    ann = annotation(label, len(first["command"]))
                    for profile, trace in zip(profiles, (first, second), strict=True):
                        if len(trace["held"]) != len(trace["command"]):
                            raise ValueError("Incomplete hold trace")
                        measures = compare_hold(trace["held"][:, i], ann)
                        grip = None
                        if ann:
                            a, b, _ = ann
                            dy = (
                                trace["simulated"][a:b, i * 6 + 5]
                                - trace["measured"][a:b, i * 6 + 5]
                            )
                            grip = abs(dy).mean()
                        camera = (
                            camera_check(
                                trace["cubes_m"][:, j],
                                obs[:, j],
                                eye,
                                ann,
                                task == "sort",
                            )
                            if images
                            else {}
                        )
                        yield dict(
                            split=split,
                            task=task,
                            episode=ep,
                            side=side,
                            cube=color,
                            profile=profile,
                            length=len(trace["command"]),
                            jaw_held_pp=grip,
                            **measures,
                            **camera,
                            **impulse_check(trace, color, side),
                        )


def summary(rows, profiles):
    groups = [
        ("all", "both"),
        ("lift", "right"),
        ("stack", "right"),
        ("sort", "left"),
        ("sort", "right"),
    ]
    for task, side in groups:
        for profile in profiles:
            items = [
                r
                for r in rows
                if r["profile"] == profile
                and (task == "all" or (task == r["task"] and side == r["side"]))
            ]
            out = {
                "split": rows[0]["split"],
                "task": task,
                "side": side,
                "profile": profile,
                "streams": len(items),
                "annotated": sum(r["annotated"] for r in items),
                "matched": sum(r["matched"] or 0 for r in items),
                "unannotated_holds": sum(
                    r["sustained"] for r in items if not r["annotated"]
                ),
            }
            for key in (
                "overlap",
                "jaw_held_pp",
                "onset_abs_frames",
                "release_abs_frames",
                "start_mm",
                "motion_mm",
                "carry_mm",
                "final_mm",
                "real_travel_mm",
                "sim_travel_mm",
                "release_vector_mm",
                "peak_jaw_impulse_mns",
                "penetration_mm",
                "peak_cube_speed_m_s",
            ):
                if key not in items[0]:
                    continue
                values = [r[key] for r in items if r[key] is not None]
                out[key + "_n"] = len(values)
                out[key] = np.mean(values) if values else None
                out[key + "_median"] = np.median(values) if values else None
                out[key + "_p90"] = np.percentile(values, 90) if values else None
            yield out


def paired(rows, profiles, draws=10000):
    """Paired mean differences. Resample episodes within each task.

    Keep both Sort hands together, weighting each eligible hand once. Timing
    statistics use the intersection of sustained matches. Overlap and matched
    counts include misses. Visibility comes from the recording alone.
    """

    def keyed(profile):
        return {
            (r["task"], r["episode"], r["side"]): r
            for r in rows
            if r["profile"] == profile
        }

    old, new = map(keyed, profiles)
    if old.keys() != new.keys() or len(rows) != 2 * len(old):
        raise ValueError("Missing or duplicate hand trace")
    keys = sorted(old)
    episodes = sorted({k[:2] for k in keys})
    lookup = {label: i for i, label in enumerate(episodes)}
    group = np.array([lookup[k[:2]] for k in keys])
    rng = np.random.default_rng(5101)
    tasks = np.array([task for task, _ in episodes])
    resample = np.column_stack(
        [
            rng.choice(
                np.flatnonzero(tasks == task), (draws, int((tasks == task).sum()))
            )
            for task in TASKS
            if (tasks == task).any()
        ]
    )

    def pooled(v):
        return np.bincount(group, weights=v, minlength=len(episodes))[resample].sum(
            axis=1
        )

    for name in (
        "matched",
        "overlap",
        "jaw_held_pp",
        "onset_abs_frames",
        "release_abs_frames",
        "motion_mm",
        "carry_mm",
        "final_mm",
        "release_vector_mm",
        "penetration_mm",
    ):
        x, y = (np.array([g[k].get(name) for k in keys], float) for g in (old, new))
        raw_x, raw_y = np.isfinite(x), np.isfinite(y)
        ok = raw_x & raw_y
        if not ok.any():
            continue
        n = pooled(ok)
        delta = pooled(np.where(ok, y - x, 0.0))
        valid = n > 0
        diff = delta[valid] / n[valid]
        yield {
            "split": rows[0]["split"],
            "measure": name,
            "old_n": int(raw_x.sum()),
            "new_n": int(raw_y.sum()),
            "paired_n": int(ok.sum()),
            "episodes": len(np.unique(group[ok])),
            "old": x[ok].mean(),
            "new": y[ok].mean(),
            "change": (y[ok] - x[ok]).mean(),
            "lower95": np.percentile(diff, 2.5),
            "upper95": np.percentile(diff, 97.5),
            "valid_draws": int(valid.sum()),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--images", type=Path, help="Outputs from scripts.extract_motor_video"
    )
    p.add_argument(
        "--profiles", nargs=2, choices=PROFILES, default=("tracking", "physical")
    )
    p.add_argument("--split", choices=("val", "test", "train", "both"), required=True)
    args = p.parse_args()
    if len(set(args.profiles)) != 2:
        p.error("Choose two different profiles")
    output = args.root / f"contacts-{args.split}"
    records, totals, intervals = [], [], []
    for split in ("val", "test") if args.split == "both" else [args.split]:
        rows = list(evaluate(args.root, args.images, split, args.profiles))
        records.extend(rows)
        totals.extend(summary(rows, args.profiles))
        intervals.extend(paired(rows, args.profiles))
    output.mkdir(exist_ok=True)
    write(output / "events.csv", records)
    write(output / "summary.csv", totals)
    write(output / "paired.csv", intervals)
    for r in totals:
        if r["task"] == "all":
            print(
                r["split"],
                r["profile"],
                f"{r['matched']}/{r['annotated']} matched",
                f"mean overlap {r['overlap']:.3f}",
            )
    print(output)


if __name__ == "__main__":
    main()
