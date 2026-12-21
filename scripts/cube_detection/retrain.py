"""Retrain the cube segmenter and compare checkpoints on labeled validation episodes."""

import argparse
import json
from hashlib import sha256
from html import escape
from pathlib import Path

import cv2
import torch

from . import pilot
from .annotate import load_labels
from .sample import DATA

METHODS = {
    "color": "Color filter",
    "fold-0": "Previous fold 0",
    "fold-1": "Previous fold 1",
    "retrained": "Retrained",
}


def episodes(frames):
    return {(row["task"], row["episode"]) for row in frames}


def image_digests(originals):
    return {sha256(image).digest() for image, _ in originals}


def checked_model(checkpoint):
    if tuple(checkpoint["size"]) != pilot.SIZE:
        raise ValueError("Checkpoint uses a different image size")
    model = pilot.CubeNet()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def annotation_status(status):
    return "fully hidden" if status == "occluded" else status.replace("_", " ")


def compare(
    models,
    inputs,
    known,
    frames,
    originals,
    output,
    *,
    methods=METHODS,
    mask_variants=None,
    score=pilot.result,
):
    with torch.inference_mode():
        maps = {
            name: torch.cat(
                [model(batch).sigmoid() for batch in inputs.split(8)]
            ).numpy()
            for name, model in models.items()
        }

    observations = []
    for i, (frame, (image, targets)) in enumerate(zip(frames, originals, strict=True)):
        height, width = image.shape[:2]
        labels = load_labels(frame["id"])
        for channel, cube in enumerate(pilot.COLORS):
            if not known[i, channel]:
                continue
            truth = targets[channel]
            status = labels[cube]["status"]
            visible = bool(truth.any())
            context_masks = (
                {}
                if visible
                else {
                    other: targets[j]
                    for j, other in enumerate(pilot.COLORS)
                    if other != cube and known[i, j] and targets[j].any()
                }
            )
            masks = {"color": pilot.color_mask(image, cube, frame["camera"])}
            masks.update(
                {
                    name: cv2.resize(
                        probabilities[i, channel],
                        (width, height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    >= 0.5
                    for name, probabilities in maps.items()
                }
            )
            if mask_variants:
                masks.update(
                    {
                        name: transform(masks[source], image)
                        for name, (source, transform) in mask_variants.items()
                    }
                )
            filename = f"{frame['id']}-{cube}.jpg"
            annotation_title = f"Annotation: {cube} {annotation_status(status)}"
            if context_masks:
                context_color = next(iter(context_masks)).capitalize()
                annotation_title = (
                    f"{context_color} label ({cube} {annotation_status(status)})"
                )
            pilot.visual(
                image,
                [truth, *masks.values()],
                filename,
                cube,
                output=output,
                annotation_context=context_masks,
                titles=[
                    annotation_title,
                    *(methods[name] for name in masks),
                ],
            )
            observations.append(
                {
                    **frame,
                    "cube": cube,
                    "image": filename,
                    "visible": visible,
                    "label_status": status,
                    "context_cubes": list(context_masks),
                    "annotation_pixels": int(truth.sum()),
                    **{name: score(mask, truth) for name, mask in masks.items()},
                }
            )
    return observations


def write_gallery(output, rows, methods=METHODS, *, title="Held-out cube detections"):
    content = []
    for row in sorted(
        rows,
        key=lambda row: (
            row.get("evaluation_rank", row.get("priority_rank", 0)),
            row["id"],
            not row["visible"],
            row["cube"] != "green",
        ),
    ):
        scores = []
        for method, method_title in methods.items():
            value = row[method]
            score = (
                f"IoU {value['iou']:.2f}" if row["visible"] else f"{value['pixels']} px"
            )
            scores.append(f"{method_title} {score}")
        filename = escape(row["image"])
        frame_id = escape(row["id"])
        cube = escape(row["cube"].capitalize())
        status = escape(
            annotation_status(
                row.get("label_status", "visible" if row["visible"] else "absent")
            )
        )
        context = ", ".join(escape(color) for color in row.get("context_cubes", []))
        note = (
            f'<div class="frame-id">Annotation also shows the {context} cube for context.</div>'
            if context
            else ""
        )
        content.append(
            f"<figure><figcaption><strong>{cube} cube · {status}</strong>"
            f' <span class="frame-id">{frame_id}</span>{note}<div>'
            + escape(" · ".join(scores))
            + f'</div></figcaption><a href="{filename}"><img loading="lazy" src="{filename}"'
            f' alt="{cube} cube {status} in {frame_id}, with annotation and prediction overlays"></a></figure>'
        )
    (output / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>{escape(title)}</title>'
        "<style>body{font:16px system-ui;max-width:1600px;margin:20px auto;padding:0 12px;"
        "color:#192632}figure{margin:0 0 16px}img{width:100%;height:auto}"
        "figcaption{padding:7px 0}.frame-id{color:#4b606e;margin-left:.5em}</style>"
        f"<h1>{escape(title)}</h1><p>Each row scores one cube color. "
        "When the target cube is absent, the annotation panel can show the other cube’s "
        "saved mask for context. Scores and prediction panels refer to the target color.</p>"
        "<p>Visible masks count as found at IoU ≥ 0.50. "
        "On an absent cube, 40 or more predicted pixels count as a false positive.</p>"
        + "".join(content),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--output", type=Path, default=DATA / "priority-retrain")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    x, y, known, train_frames, train_images = pilot.load()
    test_x, _, test_known, test_frames, test_images = pilot.load("validation")
    if not train_frames or not test_frames:
        raise ValueError("Both development and validation need saved labels")
    train_episodes = episodes(train_frames)
    test_episodes = episodes(test_frames)
    if train_episodes & test_episodes or image_digests(train_images) & image_digests(
        test_images
    ):
        raise ValueError("Validation overlaps the training episodes or images")

    models = {}
    previous_checkpoints = {}
    for fold in (0, 1):
        name = f"fold-{fold}"
        path = pilot.OUT / f"{name}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        # Each pilot fold trained on the episodes held out by the other fold.
        other = torch.load(
            pilot.OUT / f"fold-{1 - fold}.pt",
            map_location="cpu",
            weights_only=True,
        )
        if test_episodes & set(other["held_out_episodes"]):
            raise ValueError(f"Validation overlaps training data for {path.name}")
        previous_checkpoints[name] = str(path.relative_to(DATA))
        models[name] = checked_model(checkpoint)

    args.output.mkdir(parents=True, exist_ok=False)
    seed = 42
    torch.manual_seed(seed)
    model = pilot.CubeNet()
    print(
        f"Training on {len(train_frames)} development frames. "
        f"Validation has {len(test_frames)} frames.",
        flush=True,
    )
    pilot.train(model, x, y, known, args.epochs, seed)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "size": pilot.SIZE,
            "training_episodes": sorted(train_episodes),
            "held_out_episodes": sorted(test_episodes),
        },
        args.output / "model.pt",
    )

    models["retrained"] = model.eval()
    rows = compare(models, test_x, test_known, test_frames, test_images, args.output)
    metrics = {
        "epochs": args.epochs,
        "seed": seed,
        "previous_checkpoints": previous_checkpoints,
        "train_frame_count": len(train_frames),
        "train_label_count": int(known.sum()),
        "train_episode_count": len(train_episodes),
        "train_priority_frame_count": sum(
            "priority_rank" in row for row in train_frames
        ),
        "train_frames": [row["id"] for row in train_frames],
        "validation_frame_count": len(test_frames),
        "validation_label_count": len(rows),
        "validation_episodes": sorted(test_episodes),
        "validation_frames": [row["id"] for row in test_frames],
        "results": pilot.summarize(rows, METHODS),
        "by_camera": {
            camera: pilot.summarize(
                [row for row in rows if row["camera"] == camera], METHODS
            )["all/all"]
            for camera in sorted({row["camera"] for row in rows})
        },
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.output / "observations.json").write_text(json.dumps(rows, indent=2) + "\n")
    write_gallery(args.output, rows)
    print(json.dumps(metrics["results"]["all/all"], indent=2), flush=True)


if __name__ == "__main__":
    main()
