"""Offline baseline for the auxiliary red-cube prediction on recorded Lift starts."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from scripts.check_mt01_stack_inputs import course_starts, inspect_start, load_model
from scripts.finetune_mt01_wrist import adapted
from scripts.mt01_wrist_rollout import MODEL, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    model = adapted(load_model(MODEL), ROOT / "output/mt01-wrist/home-corrected.safetensors")
    data = ROOT / "dataset/lerobot-v3-real-bc-v1/real/lift"
    rows = [inspect_start(model, *s, task_id=0) for s in course_starts(data)]
    if not rows:
        raise ValueError("No starts found")
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    distances = [r["red_distance_px"] for r in rows if r["red_distance_px"] != ""]
    print(len(distances), "usable of", len(rows), "p50, p95, max", np.percentile(distances, [50, 95, 100]))


if __name__ == "__main__":
    main()
