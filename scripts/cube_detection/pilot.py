"""Train an RGB cube segmentation pilot and evaluate on unseen episodes."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.occlusion.masks import contour

from .annotate import decode_mask, load_labels
from .sample import DATA, ROOT

OUT = DATA / "pilot"
SIZE = (320, 240)
COLORS = ("red", "green")


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class CubeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(3, 12)
        self.down = block(12, 24)
        self.middle = block(24, 40)
        self.up = block(64, 24)
        self.last = block(36, 12)
        self.head = nn.Conv2d(12, 2, 1)

    def forward(self, image):
        first = self.first(image)
        down = self.down(F.max_pool2d(first, 2))
        middle = self.middle(F.max_pool2d(down, 2))
        up = self.up(
            torch.cat((F.interpolate(middle, scale_factor=2, mode="nearest"), down), 1)
        )
        return self.head(
            self.last(
                torch.cat((F.interpolate(up, scale_factor=2, mode="nearest"), first), 1)
            )
        )


def load(split="development", *, frame_ids=None):
    images, targets, known, meta, original = [], [], [], [], []
    manifest = json.loads((DATA / "manifest.json").read_text())["rows"]
    for row in manifest:
        if row["split"] != split or (
            frame_ids is not None and row["id"] not in frame_ids
        ):
            continue
        labels = load_labels(row["id"])
        if not any(a["status"] != "unsure" for a in labels.values()):
            continue
        image = cv2.imread(str(ROOT / row["source"]))
        if image is None:
            raise OSError(row["source"])
        target = np.zeros((2, 480, 640), np.uint8)
        valid = np.zeros(2, bool)
        for channel, color in enumerate(COLORS):
            label = labels.get(color)
            valid[channel] = label is not None and label["status"] != "unsure"
            if valid[channel] and label["status"] == "visible":
                target[channel] = decode_mask(label["png"])
        resized = [
            cv2.resize(t, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            for t in target
        ]
        rgb = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)[:, :, ::-1]
        images.append(rgb.transpose(2, 0, 1).copy())
        targets.append(resized)
        known.append(valid)
        original.append((image, target.astype(bool)))
        meta.append(row)
    return (
        torch.tensor(np.asarray(images)).float() / 255,
        torch.tensor(np.asarray(targets)),
        torch.tensor(np.asarray(known)),
        meta,
        original,
    )


def train(model, images, targets, known, epochs, seed, *, learning_rate=0.002):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate / 10
    )
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in torch.randperm(len(images), generator=generator).split(8):
            x, y, valid = images[batch], targets[batch], known[batch]
            gain = 0.78 + 0.44 * torch.rand((len(batch), 3, 1, 1), generator=generator)
            exposure = 0.82 + 0.36 * torch.rand(
                (len(batch), 1, 1, 1), generator=generator
            )
            x = ((x * gain + (exposure - 1) * 0.25) * exposure).clamp(0, 1)
            if torch.rand((), generator=generator) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            logits = model(x)[valid]
            y = y[valid]
            probability = logits.sigmoid()
            pos = y.sum((-1, -2))
            loss_map = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            # Normalize each foreground and background separately. Small
            # overhead masks should contribute even next to large wrist masks.
            positive = (loss_map * y).sum((-1, -2)) / pos.clamp_min(1)
            negative = (loss_map * (1 - y)).sum((-1, -2)) / (1 - y).sum(
                (-1, -2)
            ).clamp_min(1)
            dice = 1 - (2 * (probability * y).sum((-1, -2)) + 1) / (
                (probability + y).sum((-1, -2)) + 1
            )
            loss = (negative + (positive + dice) * (pos > 0)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        schedule.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{epochs} loss {np.mean(losses):.4f}", flush=True)


def color_mask(im, color, camera):
    mask = np.zeros(im.shape[:2], np.uint8)
    detected = contour(cv2.split(im), color == "green", camera == "front")
    if detected:
        cv2.fillPoly(mask, [np.asarray(detected[1], np.int32)], 1)
    return mask.astype(bool)


def result(predicted, truth):
    intersection = np.count_nonzero(predicted & truth)
    union = np.count_nonzero(predicted | truth)
    return {
        "pixels": int(predicted.sum()),
        "iou": float(intersection / union) if truth.any() else None,
    }


def visual(im, masks, name, cube, *, output=OUT, titles=None, annotation_context=None):
    colors = {"green": np.array([45, 237, 82]), "red": np.array([60, 85, 255])}
    tiles = []
    if titles is None:
        titles = ["Annotation", "Color filter", "Trained model"]
    for index, (label, mask) in enumerate(zip(titles, masks, strict=True)):
        tile = im.copy()
        tile[mask] = 0.52 * tile[mask] + 0.48 * colors[cube]
        if index == 0:
            outline = mask.copy()
            for other, context_mask in (annotation_context or {}).items():
                tile[context_mask] = 0.52 * tile[context_mask] + 0.48 * colors[other]
                outline |= context_mask
        tile = cv2.resize(tile, (320, 240))
        if index == 0 and outline.any():
            scaled = cv2.resize(
                outline.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST
            )
            contours, _ = cv2.findContours(
                scaled, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(tile, contours, -1, (20, 20, 20), 2)
            cv2.drawContours(tile, contours, -1, (245, 245, 245), 1)
        tile = cv2.copyMakeBorder(
            tile, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 30, 33)
        )
        cv2.putText(tile, label, (9, 18), 0, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(output / name), np.hstack(tiles))


def summarize(rows, methods=("color", "model")):
    report = {}
    for task in ("all", "lift", "sort"):
        for color in ("all", *COLORS):
            group = [
                r
                for r in rows
                if task in ("all", r["task"]) and color in ("all", r["cube"])
            ]
            if not group:
                continue
            visible = [r for r in group if r["visible"]]
            negative = [r for r in group if not r["visible"]]
            report[f"{task}/{color}"] = {
                "visible": len(visible),
                "negative": len(negative),
            }
            for method in methods:
                report[f"{task}/{color}"][method] = {
                    "found_iou50": sum(r[method]["iou"] >= 0.5 for r in visible),
                    "median_iou": float(np.median([r[method]["iou"] for r in visible]))
                    if visible
                    else None,
                    "false_positives": sum(r[method]["pixels"] >= 40 for r in negative),
                }
    return report


def folds(meta):
    # Both labeled Sort episodes appear once as a held-out episode. Distribute
    # Lift episodes between folds using a fixed episode ordering, never frames.
    groups = {}
    for task in sorted({m["task"] for m in meta}):
        episodes = sorted({m["episode"] for m in meta if m["task"] == task})
        groups.update({(task, episode): i % 2 for i, episode in enumerate(episodes)})
    return np.array([groups[m["task"], m["episode"]] for m in meta])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    x, y, known, meta, originals = load()
    split = folds(meta)
    if len(set(split)) != 2:
        raise ValueError("Pilot needs multiple labeled episodes")
    rows = []
    for fold in [0, 1]:
        torch.manual_seed(42 + fold)
        model = CubeNet()
        test = np.flatnonzero(split == fold)
        print(f"Fold {fold}: {len(x) - len(test)} train, {len(test)} test", flush=True)
        train(
            model,
            x[split != fold],
            y[split != fold],
            known[split != fold],
            args.epochs,
            42 + fold,
        )
        model.eval()
        with torch.inference_mode():
            maps = torch.cat(
                [
                    model(x[batch]).sigmoid()
                    for batch in np.array_split(test, max(1, len(test) // 8))
                ]
            ).numpy()
        torch.save(
            {
                "state_dict": model.state_dict(),
                "size": SIZE,
                "held_out_episodes": sorted(
                    {(meta[i]["task"], meta[i]["episode"]) for i in test}
                ),
            },
            OUT / f"fold-{fold}.pt",
        )
        for index, probabilities in zip(test, maps, strict=True):
            row = meta[index]
            im, truth = originals[index]
            for channel, cube in enumerate(COLORS):
                if not known[index, channel]:
                    continue
                prob = cv2.resize(
                    probabilities[channel], (640, 480), interpolation=cv2.INTER_LINEAR
                )
                predicted = prob >= 0.5
                baseline = color_mask(im, cube, row["camera"])
                reference = truth[channel]
                file = f"{row['id']}-{cube}.jpg"
                visual(im, [reference, baseline, predicted], file, cube)
                rows.append(
                    {
                        **row,
                        "cube": cube,
                        "fold": fold,
                        "image": file,
                        "visible": bool(reference.any()),
                        "model": result(predicted, reference),
                        "color": result(baseline, reference),
                    }
                )
    reports = {
        "frame_count": len(meta),
        "label_count": len(rows),
        "episodes": {
            task: len({r["episode"] for r in meta if r["task"] == task})
            for task in {r["task"] for r in meta}
        },
        "cameras": dict(Counter(r["camera"] for r in meta)),
        "results": summarize(rows),
    }
    (OUT / "metrics.json").write_text(json.dumps(reports, indent=2))
    (OUT / "observations.json").write_text(json.dumps(rows, indent=2))
    gallery(rows)
    print(json.dumps(reports, indent=2), flush=True)


def gallery(rows):
    content = []
    rows.sort(
        key=lambda r: (
            r["cube"] != "green",
            not r["visible"],
            -abs((r["model"]["iou"] or 0) - (r["color"]["iou"] or 0)),
        )
    )
    for row in rows:

        def score(method, row=row):
            value = row[method]["iou"]
            return (
                f"IoU {value:.2f}"
                if value is not None
                else f"{row[method]['pixels']} predicted px"
            )

        content.append(
            f"<figure><figcaption>{row['task'].title()} {row['episode']}, frame {row['frame']} · "
            f"{row['camera']} · {row['cube']} · Color {score('color')} · Model {score('model')}"
            f'</figcaption><a href="{row["image"]}"><img loading="lazy" src="{row["image"]}" alt="Mask comparison"></a></figure>'
        )
    (OUT / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Cube segmentation pilot</title>'
        "<style>body{font:16px system-ui;max-width:1000px;margin:20px auto;padding:0 12px;color:#192632}"
        "figure{margin:0 0 16px}img{width:100%;height:auto}figcaption{padding:7px 0}</style>"
        "<h1>Cube segmentation pilot</h1><p>Each model prediction comes from a fold trained "
        "on other episodes. Each row shows your annotation, the color filter, and the trained model.</p>"
        + "".join(content)
    )


if __name__ == "__main__":
    main()
