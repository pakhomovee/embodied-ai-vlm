"""Compare pretrained MobileSAM proposals with the Sort green color detector."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.m3t.replay import original
from scripts.occlusion.masks import contour

OUT = Path("runs/cube-detection")
# Include previously reviewed poses, candidate color-filter misses and out-of-view controls.
CASES = [
    (8, 252, "front"),
    (8, 252, "left_wrist"),
    (53, 205, "front"),
    (53, 205, "left_wrist"),
    (21, 167, "left_wrist"),
    (94, 130, "left_wrist"),
    (59, 342, "front"),
    (59, 342, "left_wrist"),
    (92, 242, "front"),
    (92, 242, "left_wrist"),
    (13, 188, "front"),
    (73, 152, "left_wrist"),
    (3, 220, "left_wrist"),
    (48, 120, "front"),
]


def choose(proposals, image, overhead):
    """Use green appearance to identify a proposed object, leaving its mask intact."""
    blue, green, red = np.moveaxis(image.astype(np.float32), -1, 0)
    chroma = green - np.maximum(blue, red)
    best = None
    best_score = -np.inf
    for proposal in proposals:
        area = proposal["area"]
        if not (20 <= area <= (10000 if overhead else 210000)):
            continue
        values = chroma[proposal["segmentation"]]
        chromatic = float(np.mean(values > 8))
        if chromatic < 0.38:
            continue
        score = (
            chromatic
            + 0.32 * proposal["predicted_iou"]
            + 0.12 * np.log1p(np.clip(np.median(values), 0, 100) / 10)
        )
        if score > best_score:
            best, best_score = proposal, score
    return best


def panel(image, mask, bounds, label, color):
    shown = image.copy()
    if mask is not None:
        shown[mask] = np.rint(0.55 * shown[mask] + 0.45 * np.array(color)).astype(
            np.uint8
        )
        edges, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(shown, edges, -1, color, 2, cv2.LINE_AA)
    x, y, w, h = bounds
    shown = cv2.resize(shown[y : y + h, x : x + w], (320, 240))
    cv2.rectangle(shown, (0, 0), (320, 25), (22, 24, 25), -1)
    cv2.putText(shown, label, (7, 17), 0, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return shown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT / "MobileSAM")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(args.source.resolve()), str((OUT / "deps").resolve())]
    from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry

    torch.set_num_threads(5)
    checkpoint = args.source / "weights" / "mobile_sam.pt"
    model = (
        sam_model_registry["vit_t"](checkpoint=str(checkpoint)).eval().to(args.device)
    )
    generator = SamAutomaticMaskGenerator(
        model,
        points_per_side=16,
        points_per_batch=16,
        pred_iou_thresh=0.69,
        stability_score_thresh=0.82,
        min_mask_region_area=0,
    )
    cases = []
    for e, frame, view in CASES:
        started = time.monotonic()
        im = original(e, frame, view)
        baseline = contour(cv2.split(im), True, view == "front")
        old = None
        if baseline:
            mask = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.asarray(baseline[1], np.int32)], 1)
            old = mask.astype(bool)
        with torch.inference_mode():
            proposals = generator.generate(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        found = choose(proposals, im, view == "front")
        new = found["segmentation"] if found is not None else None
        bounds = (0, 0, 640, 480)
        if view == "front" and (old is not None or new is not None):
            ys, xs = np.where(old if old is not None else new)
            x, y = np.clip(
                [np.median(xs) - 112, np.median(ys) - 84], [0, 0], [416, 312]
            ).astype(int)
            bounds = (x, y, 224, 168)
        tiles = [
            panel(im, None, bounds, f"Sort {e} / {frame} / {view}", (0, 0, 0)),
            panel(
                im,
                old,
                bounds,
                "Color filter" if old is not None else "Color filter / no mask",
                (0, 174, 255),
            ),
            panel(
                im,
                new,
                bounds,
                "MobileSAM proposal"
                if new is not None
                else "MobileSAM / no proposal selected",
                (255, 215, 0),
            ),
        ]
        filename = f"sort-{e}-{frame}-{view}.jpg"
        cv2.imwrite(str(args.output / filename), np.hstack(tiles))
        if new is not None:
            cv2.imwrite(
                str(args.output / f"sort-{e}-{frame}-{view}-mask.png"),
                new.astype(np.uint8) * 255,
            )
        row = {
            "episode": e,
            "frame": frame,
            "view": view,
            "color_pixels": 0 if old is None else int(old.sum()),
            "sam_pixels": 0 if new is None else int(new.sum()),
            "proposals": len(proposals),
            "seconds": round(time.monotonic() - started, 2),
            "image": filename,
        }
        cases.append(row)
        print(row, flush=True)
    (args.output / "metrics.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
                "cases": cases,
            },
            indent=2,
        )
    )
    rule = "Orange shows the color filter. Cyan shows a MobileSAM mask selected by green appearance."
    figures = "".join(
        f'<figure><img src="{c["image"]}" alt="Sort comparison"></figure>'
        for c in cases
    )
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Sort cube segmentation</title>'
        "<style>body{font:16px system-ui;max-width:980px;margin:24px auto;padding:0 12px;color:#162229}"
        "figure{margin:0 0 16px}img{width:100%;height:auto}</style>"
        f"<h1>Sort cube segmentation</h1><p>{rule}</p>{figures}"
    )


if __name__ == "__main__":
    main()
