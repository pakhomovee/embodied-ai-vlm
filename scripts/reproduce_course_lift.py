"""Reproduce the 50.75 mm Lift in SAPIEN and compare every target. Simulation only."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from scripts.auto_lift_sim import run

ROOT = Path(__file__).resolve().parents[1]

# Reference arrays are generated in simulation, with the original home calibration.
# SHA-256 of each ordered list of six-axis vectors (little-endian float64), captured
# on the original course runner before sharing its action method with the live monitor.
RESET_SHA = "56407cde31f6bf42ddb204f488dc304d33dee3a0c34885c23ee6511e749a25db"
LIFT_SHA = "13f914974d273fd374d6627f5eb5d644b9a70da60cb7cbab6f394a825671da7a"


def verify_reference(result):
    review = result["lift_target_review"]
    return {
        "reset_matches": result.get("reset_steps") == 62 and result.get("reset_target_sha256") == RESET_SHA,
        "lift_matches": review["commands"] == 155 and review["target_sha256"] == LIFT_SHA,
        "outcome_matches": (
            result["reason"] == "success"
            and result["lift_mm"] == 50.75
            and result["first_close"] == 139
            and result["grasp"]
            and result["continuous_simulated_hold"]
            and result["physical_commands"] == 0
        ),
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    folder = ROOT / "runs" / "console-v2"
    folder.mkdir(parents=True, exist_ok=True)
    trial = Path(mkdtemp(dir=folder, prefix="course-lift-"))
    print("SAPIEN only. No robot connection.", trial, flush=True)
    result = run(
        trial / "simulation",
        ticks=[2217, 1196, 2782, 2803, 2139, 2380],
        settle_ticks=[2215, 1015, 2892, 2825, 2139, 2380],
        depth=250,
        fitted=True,
        record_targets=True,
        clip_lift=False,
        print_result=False,
    )
    match = verify_reference(result)
    review = result["lift_target_review"]
    (trial / "comparison.json").write_text(json.dumps({**match, **review}, indent=2) + "\n")
    print(f"Lift {result['lift_mm']} mm. Exact reference match = {all(match.values())}")
    print(f"{review['commands']} policy targets passed the home_right joint limits.")
    print("Smallest margins in ticks", review["min_margin_ticks"])
    if not all(match.values()):
        raise SystemExit("Simulation differed from the recorded reference. See comparison.json.")


if __name__ == "__main__":
    main()
