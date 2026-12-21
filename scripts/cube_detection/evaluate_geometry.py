"""Measure straight-edge mask refinement on the two recorded Sort benchmarks."""

import argparse
import json
from pathlib import Path
from statistics import median

import cv2
import torch

from . import evaluate_batch, geometry, pilot, retrain
from .sample import DATA

METHODS = {
    "color": "Color filter",
    "retrained": "Raw model",
    "straight_edges": "Straight-edge model",
    "image_aligned": "Image-aligned edges",
}


def score(predicted, truth):
    return {
        **pilot.result(predicted, truth),
        "boundary_f1": geometry.boundary_f1(predicted, truth),
    }


def summarize(rows, cube):
    result = pilot.summarize(rows, METHODS).get(f"all/{cube}")
    if not result:
        return None
    visible = [r for r in rows if r["visible"] and cube in ("all", r["cube"])]
    for method in METHODS:
        result[method]["median_boundary_f1"] = (
            median(row[method]["boundary_f1"] for row in visible) if visible else None
        )
    return result


def compare_split(model, split, ids, output):
    x, _, known, frames, originals = pilot.load(split, frame_ids=ids)
    if {r["id"] for r in frames} != ids:
        raise ValueError(f"{split} is missing labels for the recorded benchmark")
    output.mkdir()
    rows = retrain.compare(
        {"retrained": model},
        x,
        known,
        frames,
        originals,
        output,
        methods=METHODS,
        mask_variants={
            "straight_edges": (
                "retrained",
                lambda mask, image: geometry.refine_mask(mask),
            ),
            "image_aligned": ("retrained", geometry.refine_mask),
        },
        score=score,
    )
    retrain.write_gallery(
        output, rows, METHODS, title=f"Straight-edge masks on {split} frames"
    )
    (output / "observations.json").write_text(json.dumps(rows, indent=2) + "\n")
    return {
        "frames": len(frames),
        "results": {cube: summarize(rows, cube) for cube in ("all", *pilot.COLORS)},
        "green_by_lighting": {
            group: summarize([row for row in rows if row["id"] in ids], "green")
            for group, ids in evaluate_batch.LIGHTING.items()
            if any(row["id"] in ids for row in rows)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "straight-edge-results")
    args = parser.parse_args()
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    base = DATA / "priority-retrain"
    model = retrain.checked_model(
        torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    )
    previous = json.loads((base / "metrics.json").read_text())
    evaluation = json.loads(
        (DATA / "held-out-sort-results" / "observations.json").read_text()
    )
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = {
        "checkpoint": str(base.relative_to(DATA) / "model.pt"),
        "boundary_tolerance_px": 2,
        "min_fit_pixels": geometry.MIN_FIT_PIXELS,
        "min_fit_agreement": geometry.MIN_MASK_AGREEMENT,
        "validation": compare_split(
            model,
            "validation",
            set(previous["validation_frames"]),
            args.output / "validation",
        ),
        "evaluation": compare_split(
            model,
            "evaluation",
            {row["id"] for row in evaluation},
            args.output / "evaluation",
        ),
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
