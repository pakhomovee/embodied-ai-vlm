"""Fine-tune a cube checkpoint with human labels from its own errors."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from . import pilot, retrain
from .sample import DATA

METHODS = {
    "color": "Color filter",
    "retrained": "Before fine-tuning",
    "fine_tuned": "After fine-tuning",
}
FOREGROUND_IOU = 0.90
CORRECTION_REPEATS = 5
EPOCHS = 6
LEARNING_RATE = 0.0003
SEED = 43


def evaluate(before, after, data, output, title):
    x, _, known, frames, originals = data
    output.mkdir()
    rows = retrain.compare(
        {"retrained": before, "fine_tuned": after},
        x,
        known,
        frames,
        originals,
        output,
        methods=METHODS,
    )
    retrain.write_gallery(output, rows, METHODS, title=title)
    (output / "observations.json").write_text(json.dumps(rows, indent=2) + "\n")
    return {
        "frames": len(frames),
        "episodes": len(retrain.episodes(frames)),
        "results": pilot.summarize(rows, METHODS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "error-aggregation")
    args = parser.parse_args()
    torch.set_num_threads(5)
    cv2.setNumThreads(1)

    base = DATA / "priority-retrain"
    checkpoint = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    previous = json.loads((base / "metrics.json").read_text())
    observations = json.loads(
        (DATA / "held-out-sort-results" / "observations.json").read_text()
    )
    error_ids = {
        row["id"]
        for row in observations
        if row["cube"] == "green"
        and (
            row["retrained"]["iou"] < FOREGROUND_IOU
            if row["visible"]
            else row["retrained"]["pixels"] > 0
        )
    }
    if not error_ids:
        raise ValueError("No matching corrected predictions")
    replay = pilot.load("development", frame_ids=set(previous["train_frames"]))
    hard = pilot.load("evaluation", frame_ids=error_ids)
    validation = pilot.load("validation", frame_ids=set(previous["validation_frames"]))
    hard_episodes = retrain.episodes(hard[3])
    validation_episodes = retrain.episodes(validation[3])
    training_episodes = retrain.episodes(replay[3]) | hard_episodes

    if {r["id"] for r in hard[3]} != error_ids or not hard[2][:, 1].all():
        raise ValueError("A selected correction is missing its green label")
    if (
        len(replay[3]) != previous["train_frame_count"]
        or len(validation[3]) != previous["validation_frame_count"]
    ):
        raise ValueError("The original training or validation labels are incomplete")
    if training_episodes & validation_episodes:
        raise ValueError("Training and validation episodes overlap")

    other_ids = {
        row["id"]
        for row in observations
        if (row["task"], row["episode"]) not in training_episodes
    }
    remaining = pilot.load("evaluation", frame_ids=other_ids)
    train_images = retrain.image_digests(replay[4]) | retrain.image_digests(hard[4])
    if not remaining[3] or train_images & (
        retrain.image_digests(validation[4]) | retrain.image_digests(remaining[4])
    ):
        raise ValueError("Reserved comparison images are missing or overlap training")

    before = retrain.checked_model(checkpoint)
    after = retrain.checked_model(checkpoint)
    x, y, known = (
        torch.cat((replay[i], *([hard[i]] * CORRECTION_REPEATS))) for i in range(3)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    print(
        f"Fine-tuning on {len(replay[3])} replay frames and {len(hard[3])} corrected "
        f"frames repeated {CORRECTION_REPEATS} times per epoch.",
        flush=True,
    )
    pilot.train(after, x, y, known, EPOCHS, SEED, learning_rate=LEARNING_RATE)
    after.eval()
    torch.save(
        {
            "state_dict": after.state_dict(),
            "size": pilot.SIZE,
            "training_episodes": sorted(training_episodes),
            "held_out_episodes": sorted(validation_episodes),
            "correction_frames": sorted(error_ids),
        },
        args.output / "model.pt",
    )
    metrics = {
        "parent_checkpoint": str(base.relative_to(DATA) / "model.pt"),
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "green_mining_iou_threshold": FOREGROUND_IOU,
        "replay_frame_count": len(replay[3]),
        "correction_repeats": CORRECTION_REPEATS,
        "corrected_frames": sorted(error_ids),
        "corrections": evaluate(
            before,
            after,
            hard,
            args.output / "corrections",
            "Training corrections before and after fine-tuning",
        ),
        "original_validation": evaluate(
            before,
            after,
            validation,
            args.output / "validation",
            "Original validation episodes",
        ),
        "remaining_evaluation": evaluate(
            before,
            after,
            remaining,
            args.output / "remaining",
            "Other episodes from the previously scored batch",
        ),
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
