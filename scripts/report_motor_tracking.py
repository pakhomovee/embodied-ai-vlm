"""Summarize complete paired TA benchmark traces using NumPy alone.

Give the directory used for --out in benchmark_motor_tracking with --traces.
All reported means give one vote to each episode, including dual-arm trials.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "experiments/records/motor-tracking-split.json"
)
PROFILES = ("response", "tracking")
TASKS = ("lift", "stack", "sort")


def rms(v):
    return np.sqrt(np.mean(v**2))


def measures(z, common, held):
    """Use observed joint angles and the physical gripper link, in degrees and mm."""
    error = z["simulated"] - z["measured"]
    absolute = abs(error.reshape(-1, 6))
    arm = absolute[:, :5]
    distance = np.linalg.norm(z["tool_mm"] - z["reference_mm"], axis=-1)
    near = distance[z["near"]]
    original_ref = (
        z["fixed_reference_mm"] if "fixed_reference_mm" in z else z["reference_mm"]
    )
    original_tool = z["fixed_tool_mm"] if "fixed_tool_mm" in z else z["tool_mm"]
    fixed = np.linalg.norm(original_tool - original_ref, axis=-1)
    previous = np.linalg.norm(z["tool_mm"] - original_ref, axis=-1)
    if not len(near):
        raise ValueError("No near-cube samples in this recording")
    return {
        "arm_mae_deg": arm.mean(),
        "arm_rms_deg": rms(arm),
        "jaw_mae_pp": absolute[:, 5].mean(),
        "step_mae_deg": abs(np.diff(error, axis=0).reshape(-1, 6)[:, :5]).mean(),
        "tool_rms_mm": rms(distance),
        "near_rms_mm": rms(near),
        "same_fk_rms_mm": rms(fixed),
        "same_fk_near_rms_mm": rms(fixed[z["near"]]),
        "original_ref_rms_mm": rms(previous),
        "original_ref_near_rms_mm": rms(previous[z["near"]]),
        "tool_median_mm": np.median(distance),
        "tool_p95_mm": np.percentile(distance, 95),
        "arm_p95_deg": np.percentile(arm, 95),
        "under_1_deg": 100 * (arm < 1).mean(),
        "near_p95_mm": np.percentile(near, 95),
        "under_5_mm": 100 * (distance < 5).mean(),
        "near_under_5_mm": 100 * (near < 5).mean(),
        "max_tool_mm": distance.max(),
        "mae_pan": arm[:, 0].mean(),
        "mae_shoulder": arm[:, 1].mean(),
        "mae_elbow": arm[:, 2].mean(),
        "mae_flex": arm[:, 3].mean(),
        "mae_roll": arm[:, 4].mean(),
        "wrist_shared_held_deg": arm[held.ravel(), 3].mean() if held.any() else None,
        "prediction_mae_deg": abs(
            (z["setpoint"] - z["measured"]).reshape(-1, 6)[:, :5]
        ).mean(),
        "drive_mae_deg": abs(
            (z["simulated"] - z["setpoint"]).reshape(-1, 6)[:, :5]
        ).mean(),
        "common_arm_mae_deg": abs(error[:common].reshape(-1, 6)[:, :5]).mean(),
        "common_tool_rms_mm": rms(distance[:common]),
    }


def pair(root, part, task, episode, profiles=PROFILES):
    files = [root / "traces" / f"{task}-{episode}-{p}.npz" for p in profiles]
    with np.load(files[0]) as a, np.load(files[1]) as b:
        for k in ("initial", "command", "measured", "near"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{task} {episode} {k}")
        refs = [
            z["fixed_reference_mm"] if "fixed_reference_mm" in z else z["reference_mm"]
            for z in (a, b)
        ]
        np.testing.assert_allclose(
            *refs, rtol=0, atol=0.001, err_msg=f"{task} {episode} fixed frame"
        )
        common = min(int(a["ticks"]), int(b["ticks"])) // 8
        held = a["held"] & b["held"]
        held[common:] = False
        for profile, z in zip(profiles, (a, b), strict=True):
            yield dict(
                split=part,
                task=task,
                episode=episode,
                profile=profile,
                frames=len(z["command"]),
                reason=str(z["reason"]),
                ticks=int(z["ticks"]),
                near_samples=int(z["near"].sum()),
                success=int(str(z["reason"]) == "success"),
                common_frames=common,
                shared_held_samples=int(held.sum()),
                **measures(z, common, held),
            )


def grouped(rows, part, profiles=PROFILES):
    for task in ("all", *TASKS):
        for profile in profiles:
            group = [
                r
                for r in rows
                if r["profile"] == profile
                and r["split"] == part
                and task in ("all", r["task"])
            ]
            result = {
                "split": part,
                "task": task,
                "profile": profile,
                "n": len(group),
                "success": sum(r["success"] for r in group),
                "transitions": sum(r["frames"] for r in group),
                "near_samples": sum(r["near_samples"] for r in group),
                "common_frames": sum(r["common_frames"] for r in group),
                "shared_held_samples": sum(r["shared_held_samples"] for r in group),
                "shared_held_episodes": sum(
                    r["shared_held_samples"] > 0 for r in group
                ),
            }
            for name in group[0]:
                if name in result or name in ("episode", "frames", "reason", "ticks"):
                    continue
                values = [r[name] for r in group if r[name] is not None]
                result[name] = np.mean(values) if values else None
            yield result


def paired(rows, part, profiles=PROFILES):
    """Paired episode bootstrap. Preserve each task count on every draw."""
    old, new = (
        [r for r in rows if r["profile"] == p and r["split"] == part] for p in profiles
    )
    if [(r["task"], r["episode"]) for r in old] != [
        (r["task"], r["episode"]) for r in new
    ]:
        raise ValueError("Unmatched episodes")
    rng = np.random.default_rng(5101)
    tasks = np.array([r["task"] for r in old])
    draws = np.column_stack(
        [
            rng.choice(np.flatnonzero(tasks == t), (10000, int((tasks == t).sum())))
            for t in TASKS
        ]
    )
    for name in (
        "arm_mae_deg",
        "jaw_mae_pp",
        "tool_rms_mm",
        "near_rms_mm",
        "same_fk_rms_mm",
        "same_fk_near_rms_mm",
        "original_ref_rms_mm",
        "original_ref_near_rms_mm",
        "step_mae_deg",
        "success",
    ):
        x, y = (np.array([r[name] for r in group]) for group in (old, new))
        delta = (y - x)[draws].mean(1)
        yield {
            "split": part,
            "measure": name,
            "old": x.mean(),
            "new": y.mean(),
            "improved": int((y > x if name == "success" else y < x).sum()),
            "lower95": np.percentile(delta, 2.5),
            "upper95": np.percentile(delta, 97.5),
        }


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".9g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("test", "val", "train", "both"), default="test")
    parser.add_argument(
        "--profiles", nargs=2, default=PROFILES, choices=(*PROFILES, "physical")
    )
    args = parser.parse_args()
    if len(set(args.profiles)) != 2:
        parser.error("Choose two different profiles")
    manifest = json.loads(MANIFEST.read_text())
    rows, summary, intervals = [], [], []
    for part in ("test", "val") if args.split == "both" else (args.split,):
        for task in sorted(TASKS):
            for episode in sorted(manifest[task][part]):
                rows.extend(pair(args.root, part, task, episode, args.profiles))
        summary.extend(grouped(rows, part, args.profiles))
        intervals.extend(paired(rows, part, args.profiles))
    folder = args.root / f"report-{args.split}"
    folder.mkdir()
    write(folder / "per-episode.csv", rows)
    write(folder / "summary.csv", summary)
    write(folder / "paired.csv", intervals)
    for group in summary:
        if group["task"] == "all":
            print(
                group["split"],
                group["profile"],
                f"{group['arm_mae_deg']:.3f} deg",
                f"{group['tool_rms_mm']:.2f} mm",
                f"{group['success']}/{group['n']} successes",
            )
    print(folder)


if __name__ == "__main__":
    main()
