"""Score the fixed retrained checkpoint and color filter on the held-out Sort batch."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from . import pilot, retrain
from .sample import DATA

METHODS = {name: retrain.METHODS[name] for name in ("color", "retrained")}
# Group the 12 lighting candidates by the visual cues used to choose them.
LIGHTING = {
    "bright_or_glare": (
        "sort-93-230-left_wrist",
        "sort-48-120-right_wrist",
        "sort-8-260-left_wrist",
        "sort-28-177-right_wrist",
    ),
    "shadow_or_mixed": (
        "sort-93-258-left_wrist",
        "sort-38-260-left_wrist",
        "sort-48-254-left_wrist",
        "sort-58-315-left_wrist",
        "sort-63-211-left_wrist",
    ),
    "low_contrast_or_occluded_overhead": (
        "sort-13-188-front",
        "sort-58-287-front",
        "sort-88-229-front",
    ),
}


def summary(rows, cube):
    return pilot.summarize(rows, METHODS).get(f"all/{cube}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "held-out-sort-results")
    args = parser.parse_args()
    torch.set_num_threads(5)
    cv2.setNumThreads(1)

    manifest = json.loads((DATA / "manifest.json").read_text())["rows"]
    batch = {row["id"]: row for row in manifest if "evaluation_rank" in row}
    if not batch or any(row["split"] != "evaluation" for row in batch.values()):
        raise ValueError("Install the held-out evaluation batch first")
    lighting_groups = {
        identifier: group
        for group, identifiers in LIGHTING.items()
        for identifier in identifiers
    }
    if lighting_groups.keys() != {
        row["id"] for row in batch.values() if row["evaluation_group"] == "lighting"
    }:
        raise ValueError("Lighting groups do not match the held-out batch")

    checkpoint_dir = DATA / "priority-retrain"
    checkpoint = torch.load(
        checkpoint_dir / "model.pt", map_location="cpu", weights_only=True
    )
    test_episodes = retrain.episodes(batch.values())
    if test_episodes.intersection(checkpoint["training_episodes"]):
        raise ValueError("Evaluation overlaps training episodes")
    if test_episodes.intersection(checkpoint["held_out_episodes"]):
        raise ValueError("Evaluation overlaps the earlier validation batch")

    x, _, known, frames, originals = pilot.load("evaluation", frame_ids=batch)
    if not frames:
        raise ValueError("There are no scored labels in the evaluation batch")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = retrain.compare(
        {"retrained": retrain.checked_model(checkpoint)},
        x,
        known,
        frames,
        originals,
        args.output,
    )
    for row in rows:
        if row["id"] in lighting_groups:
            row["lighting_group"] = lighting_groups[row["id"]]

    metrics = {
        "checkpoint": str(checkpoint_dir.relative_to(DATA) / "model.pt"),
        "mask_probability_threshold": 0.5,
        "detection_iou_threshold": 0.5,
        "false_positive_min_pixels": 40,
        "batch_frames": len(batch),
        "scored_frames": len(frames),
        "scored_labels": len(rows),
        "evaluation_episode_count": len(test_episodes),
        "label_status_counts": {
            cube: {
                status: sum(
                    row["cube"] == cube and row["label_status"] == status
                    for row in rows
                )
                for status in ("visible", "out_of_view", "occluded")
            }
            for cube in pilot.COLORS
        },
        "results": {cube: summary(rows, cube) for cube in ("all", *pilot.COLORS)},
        "green_by_lighting": {
            group: summary(
                [row for row in rows if row.get("lighting_group") == group], "green"
            )
            for group in LIGHTING
        },
        "green_by_camera": {
            camera: summary([row for row in rows if row["camera"] == camera], "green")
            for camera in sorted({row["camera"] for row in rows})
        },
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.output / "observations.json").write_text(json.dumps(rows, indent=2) + "\n")
    retrain.write_gallery(args.output, rows, METHODS)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
