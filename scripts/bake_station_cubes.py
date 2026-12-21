"""Bake the observed lettered or numbered faces; use catalogue art for the opposite face."""

import argparse
import json

import cv2
import numpy as np

from scripts.reconstruct_station import ROOT, STATIONS
from so101.simulator.setup import default_station


def bake(station):
    sizes = 128
    spec = json.loads((ROOT / "configs/reconstruction/cube_faces.json").read_text())[
        station
    ]
    catalog = default_station().objects.catalog
    for role, info in spec.items():
        block = catalog[info["specimen"]]
        prior = cv2.imread(str(ROOT / block.face_mask), cv2.IMREAD_GRAYSCALE)
        prior = (
            cv2.resize(prior, (2 * sizes, sizes), interpolation=cv2.INTER_AREA).astype(
                float
            )
            / 255
        )
        sl = slice(info["half"] * sizes, (info["half"] + 1) * sizes)
        template = prior[:, sl]
        crops = []
        for index, (frame, quad) in enumerate(info["views"]):
            img = cv2.imread(
                str(ROOT / "runs/walkthroughs" / station / "fit" / f"{frame:05d}.jpg")
            )
            target = np.float32(
                [[0, 0], [sizes - 1, 0], [sizes - 1, sizes - 1], [0, sizes - 1]]
            )
            crop = cv2.warpPerspective(
                img,
                cv2.getPerspectiveTransform(np.float32(quad), target),
                (sizes, sizes),
            )
            # Normalize each photographed face to the same white ink. This removes
            # exposure differences between vertical and horizontal faces without flattening grain.
            intensity = crop.min(2).astype(float)
            paper = np.percentile(intensity, 98)
            pigment = np.percentile(intensity, 30)
            mark = np.clip((intensity - pigment) / max(paper - pigment, 1), 0, 1)
            quarter = max(
                range(4),
                key=lambda k: np.corrcoef(template.ravel(), np.rot90(mark, k).ravel())[
                    0, 1
                ],
            )
            # Estimate exposed pigment from the bright saturated pixels on this cube.
            # The white ink can sit on a much darker side face than its painted top.
            x, y, w, h = cv2.boundingRect(np.int32(quad))
            roi = (
                img[
                    max(0, y - h // 2) : y + h + h // 2,
                    max(0, x - w // 2) : x + w + w // 2,
                ].astype(float)
                / 255
            )
            channel = 2 if role == "red" else 1
            saturation = roi[:, :, channel] - np.max(
                np.delete(roi, channel, axis=2), axis=2
            )
            painted = roi[
                saturation >= np.percentile(saturation[saturation > 0.10], 65)
            ]
            exposed = painted[
                painted[:, channel] >= np.percentile(painted[:, channel], 75)
            ]
            # Archive camera response matrices were fitted jointly with the course pigments.
            # Anchor the diffuse color in that linear space and retain only a bounded
            # chromatic correction from the phone exposure. Ink, edges and grain use the photo.
            reference = np.asarray(block.color)[::-1]
            srgb = np.where(
                reference <= 0.0031308,
                12.92 * reference,
                1.055 * reference ** (1 / 2.4) - 0.055,
            )
            base = srgb * np.clip(
                np.median(exposed, axis=0) / np.maximum(srgb, 1e-4), 0.96, 1.04
            )
            fine = intensity - cv2.GaussianBlur(intensity, (0, 0), 2)
            color = (1 - mark[:, :, None]) * base + mark[:, :, None] * 0.90
            crop = np.rot90(np.clip(color + fine[:, :, None] / 1000, 0, 1), quarter)
            if "quarter_turns" in info:
                crop = np.rot90(crop, info["quarter_turns"][index] - quarter)
            crops.append(crop)
        photo = np.median(crops, axis=0)
        base = np.median(photo[template < 0.1], axis=0)
        atlas = (1 - prior[:, :, None]) * base + prior[:, :, None] * 0.90
        atlas[:, sl] = photo
        dest = ROOT / "assets/stations" / station / f"{role}-cube.png"
        cv2.imwrite(str(dest), np.uint8(np.rint(atlas * 255)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=STATIONS)
    bake(parser.parse_args().station)
