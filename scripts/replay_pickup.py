"""Offline-only Lift replay at the home red cube position and measured start."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from scripts import mt01_home_scene as home
from scripts.finetune_mt01_wrist import adapted
from scripts.follower_ranges import normalized
from scripts.mt01_wrist_rollout import MODEL, decoder, load_model, run
from scripts.verify_follower_pose import OUT, SCALE

D = OUT / "manual-check"


def load(path):
    return json.loads(path.read_text())


class SimulatedReadout:
    """Apply the proposed joint zero differences on both sides of the simulated drive."""

    def __init__(self, drive, bias):
        self.drive = drive
        self.bias = bias

    def read(self):
        return self.drive.read() - self.bias

    def apply(self, target):
        return self.drive.apply(np.asarray(target) + self.bias) - self.bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchored", type=Path, help="Compare the fingertip fit against the same starts")
    convention = parser.add_mutually_exclusive_group()
    convention.add_argument(
        "--aligned-angles",
        action="store_true",
        help="Use simulator joint angles directly in the policy for a paired comparison",
    )
    convention.add_argument(
        "--fixed-reference",
        action="store_true",
        help="Use the same fingertip-derived angle correction in every virtual scene",
    )
    args = parser.parse_args()
    if (args.aligned_angles or args.fixed_reference) and not args.anchored:
        parser.error("The angle comparisons require --anchored")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    model = adapted(load_model(MODEL), D.parent / "home-corrected.safetensors")
    grip = decoder(MODEL)
    capture = load(D / "pickup-02.json")
    ticks = np.asarray(capture["after"])
    measured = normalized(load(D / "installed-home-right.json"), ticks)
    xy = np.median([p["cubes"]["red"]["table_mm"] for p in capture["pairs"]], axis=0)
    grid = load(D / "lift-adjusted-check.json")
    offset = np.r_[(ticks[:5] - 2047.5) * SCALE - measured[:5], 0.0]
    offset[:4] += grid["joint_bias_from_2047_5_degrees"]
    options = SimpleNamespace(view="fitted", model=MODEL, collect=False, correct=False)
    variants = [
        ("console", np.zeros(6), D.parent / "wrist.json"),
        ("grid", offset, D / "sim-camera.json"),
        ("grid_original_mount", offset, D.parent / "wrist.json"),
    ]
    fixed = np.zeros(6)
    if args.anchored:
        original_variants = variants
        fitted = load(args.anchored / "fit.json")
        revised = offset.copy()
        revised[:4] += np.subtract(
            fitted["joint_bias_from_2047_5_degrees"], grid["joint_bias_from_2047_5_degrees"]
        )
        variants = [
            ("grid_anchored_mount", offset, args.anchored / "sim-camera.json"),
            ("anchored", revised, args.anchored / "sim-camera.json"),
            ("anchored_original_mount", revised, D.parent / "wrist.json"),
        ]
        if args.aligned_angles:
            variants[-1] = ("grid", offset, D / "sim-camera.json")
        elif args.fixed_reference:
            variants.extend(original_variants)
            fixed = revised
    for name, bias, lens in variants:
        correction = bias if args.aligned_angles else fixed
        for i, delta in enumerate([[0, 0], [8, -3], [-8, 3]]):
            case = {
                "variant": name,
                "input_pose": measured.tolist(),
                "joint_offset": bias.tolist(),
                "policy_units": "fixed"
                if args.fixed_reference
                else ("simulator" if args.aligned_angles else "console"),
                "policy_correction": correction.tolist(),
                "red_xy_mm": (xy + delta).tolist(),
                "wrist": str(lens.relative_to(OUT)) if lens.is_relative_to(OUT) else str(lens),
            }

            def reset(env, seed, case=case, bias=bias, correction=correction):
                # The physical start remains the same across the two readout conventions.
                env.station.arm.right_home_deg = (measured[:5] + bias[:5]).tolist()
                env.station.arm.right_open_pct = float(measured[5])
                home.reset_home(env, {"red": case["red_xy_mm"]})
                if not args.aligned_angles:
                    env.drives["right"] = SimulatedReadout(env.drives["right"], bias - correction)
                obs = env.observe()
                q = obs["state"]["right_arm"]
                case["settled_pose"] = q.tolist()
                expected = measured + correction
                case["settling_change"] = float(np.max(abs(q - expected)))
                return obs

            result, _ = run(
                options, model, grip(), "lift", i, load(lens), reset=reset, wrist_transform=home.balance
            )
            case.update(result)
            with (args.out / "results.jsonl").open("a") as stream:
                print(json.dumps(case, allow_nan=False), file=stream)
            print(
                name,
                delta,
                result["reason"],
                result["peak_mm"],
                round(case["settling_change"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
