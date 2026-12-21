"""Measure printed cube paint and front silhouette at reserved stationary placements."""

import argparse
import csv

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import recording


def silhouette(image, color):
    b, g, r = cv2.split(image.astype(np.int16))
    mask = (
        (g > 55) & (g - np.maximum(r, b) > 24)
        if color == "green"
        else (r > 65) & (r - np.maximum(b, g) > 40)
    ).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    if not (
        350 < area < 5500
        and 1 < x
        and 1 < y
        and x + w < image.shape[1] - 1
        and y + h < image.shape[0] - 1
    ):
        return None
    solidity = area / cv2.contourArea(cv2.convexHull(contour))
    if solidity < 0.90:
        return None
    inside = np.zeros_like(mask)
    cv2.drawContours(inside, [contour], -1, 1, cv2.FILLED)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8))
    paint = image[(inside * mask).astype(bool)]
    return area, np.median(paint[:, ::-1], axis=0), contour


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    args = parser.parse_args()
    base = replay.ROOT / "runs/walkthroughs" / args.station
    tiles = []
    with (base / "cube-materials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "task",
                "episode",
                "color",
                "real_usable",
                "sim_usable",
                "area_ratio",
                "red_difference",
                "green_difference",
                "blue_difference",
            ],
        )
        writer.writeheader()
        for (task, episode), row in replay.cases(args.station).items():
            if episode % 5 != 3:
                continue
            env = replay.replay_env(task, episode, args.station)
            try:
                path, _ = replay.initialize(env, row)
                real = recording(task, episode, "front", {0}, len(path))[0]
                sim = np.ascontiguousarray(env.world.images()["front"][:, :, ::-1])
                for color in env.roles:
                    a, b = [silhouette(im, color) for im in (real, sim)]
                    result = {
                        "task": task,
                        "episode": episode,
                        "color": color,
                        "real_usable": a is not None,
                        "sim_usable": b is not None,
                    }
                    if a is not None and b is not None:
                        result["area_ratio"] = b[0] / a[0]
                        for name, delta in zip(("red", "green", "blue"), b[1] - a[1]):
                            result[name + "_difference"] = delta
                        pair = []
                        for im, measure in [(real, a), (sim, b)]:
                            x, y, w, h = cv2.boundingRect(measure[2])
                            crop = im[
                                max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6
                            ]
                            pair.append(cv2.resize(crop, (65, 65)))
                        tile = np.vstack(
                            (np.zeros((20, 130, 3), np.uint8), np.hstack(pair))
                        )
                        cv2.putText(
                            tile,
                            f"{task} {episode} {color}",
                            (1, 14),
                            0,
                            0.41,
                            (240, 240, 240),
                            1,
                        )
                        tiles.append(tile)
                    writer.writerow(result)
            finally:
                env.close()
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack(
            [np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]
        )
        cv2.imwrite(str(base / "cube-materials.jpg"), sheet)


if __name__ == "__main__":
    main()
