"""Rectify observed tabletop patches into a metric atlas; fill unobserved areas from the station prior."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.reconstruct_station import ROOT, STATIONS
from so101.simulator.setup import default_station

ANNOTATIONS = json.loads(
    (ROOT / "configs/reconstruction/table_landmarks.json").read_text()
)
PPM = 1600


def anchors(layout, entries):
    crossbars = [
        layout.near_boundary_m + layout.tape_width_m / 2,
        layout.near_boundary_m + layout.clear_depth_m + 1.5 * layout.tape_width_m,
    ]
    world = [[crossbars[x], layout.rail_centers[y], 0.0] for x, y, _, _ in entries]
    pixels = [[2 * u, 2 * v] for _, _, u, v in entries]
    return np.float64(world), np.float64(pixels)


def bake(station, source, output, *, neutral=False):
    layout = default_station().layout
    outside = layout.beyond_divider_m + layout.tape_width_m
    width = round(PPM * (layout.working_width_m + outside))
    height = round(PPM * layout.table_depth_m)
    row, col = np.indices((height, width))
    x = layout.table_depth_m - (row + 0.5) / PPM
    y = layout.working_width_m - (col + 0.5) / PPM
    half = layout.tape_width_m / 2
    near = layout.near_boundary_m + half
    far = near + layout.clear_depth_m + 2 * half
    rails = layout.rail_centers
    tape = abs(y + half) <= half
    for i, rail in enumerate(rails):
        start = near - half if i in (0, 3) else 0
        tape |= (abs(y - rail) <= half) & (x >= start) & (x <= far + half)
    tape |= (
        ((abs(x - near) <= half) | (abs(x - far) <= half))
        & (y >= rails[0] - half)
        & (y <= rails[-1] + half)
    )
    # Sample each material away from its edges. Perspective errors otherwise
    # mix tape with laminate and leave duplicate rails in the finished atlas.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    total = np.zeros_like(x)
    weight = np.zeros_like(x)
    for view in ANNOTATIONS[station]:
        path = source / station / "fit" / f"{view['frame']:05d}.jpg"
        im = cv2.imread(str(path))
        if im is None or im.shape[:2] != (1280, 720):
            raise ValueError(f"Expected an upright 720x1280 frame at {path}")
        world, pixels = anchors(layout, view["anchors"])
        atlas = np.column_stack(
            (
                (layout.working_width_m - world[:, 1]) * PPM,
                (layout.table_depth_m - world[:, 0]) * PPM,
            )
        )
        matrix, _ = cv2.findHomography(pixels, atlas)
        mask = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(mask, [2 * np.int32(view["keep"])], 255)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        colored = (hsv[:, :, 1] > 44).astype("uint8")
        mask[cv2.dilate(colored, kernel, iterations=3) > 0] = 0
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        valid_white = (gray > 155) & (mask > 0)
        reference = np.median(gray[valid_white])
        norm = cv2.warpPerspective(
            gray.astype("float32") / reference, matrix, (width, height)
        )
        support = cv2.warpPerspective(mask, matrix, (width, height)) > 250
        dark = norm < 0.46
        observed = (dark & tape) | ((norm > 0.78) & ~tape)
        valid = cv2.erode((support & observed).astype("uint8"), kernel).astype(bool)
        # Remove illumination gradients from exposed laminate. Preserve local grain and tape variation.
        white = (valid & ~dark).astype("float32")
        denom = cv2.GaussianBlur(white, (0, 0), 8)
        smooth = cv2.GaussianBlur(norm * white, (0, 0), 8) / np.maximum(denom, 1e-5)
        paint = np.where(
            dark,
            np.clip(norm * 0.30, 0.025, 0.13),
            np.clip(0.81 + norm - smooth, 0.74, 0.87),
        )
        total[valid] += paint[valid]
        weight[valid] += 1
    # Extend grain to the boundary using only samples of the same material.
    color = np.empty_like(total)
    for region, fallback in ((tape, 0.05), (~tape, 0.81)):
        samples = weight * region
        signal = total * region
        local = cv2.GaussianBlur(signal, (0, 0), 6)
        count = cv2.GaussianBlur(samples, (0, 0), 6)
        prior = signal.sum() / samples.sum() if samples.any() else fallback
        estimate = (signal + local + 0.05 * prior) / (samples + count + 0.05)
        color[region] = estimate[region]
    output.mkdir(parents=True, exist_ok=True)
    response_file = output / "reflectance.json"
    rgb = np.broadcast_to(color[:, :, None], (*color.shape, 3))
    if response_file.exists() and not neutral:
        response = json.loads(response_file.read_text())
        ink = np.clip((0.81 - color) / 0.76, 0, 1)[:, :, None]
        gain = ink * np.array(response["tape_bgr"]) + (1 - ink) * np.array(
            response["table_bgr"]
        )
        rgb = rgb * gain
    cv2.imwrite(
        str(output / "table.png"), np.rint(255 * rgb.clip(0, 1)).astype("uint8")
    )
    cv2.imwrite(
        str(output / "table-coverage.png"), (weight * 80).clip(0, 255).astype("uint8")
    )
    # Align the four physical PCB corners across the two fitting views.
    landmarks = json.loads(
        (ROOT / "configs/reconstruction/held_out_landmarks.json").read_text()
    )
    boards = []
    for frame, corners in landmarks[station]["board_fit"].items():
        im = cv2.imread(str(source / station / "fit" / f"{int(frame):05d}.jpg"))
        rect = np.float32([[0, 95], [95, 95], [95, 0], [0, 0]])
        matrix = cv2.getPerspectiveTransform(2 * np.float32(corners), rect)
        boards.append(cv2.warpPerspective(im, matrix, (96, 96)))
    board = np.median(boards, axis=0).astype("uint8")
    cv2.imwrite(str(output / "wrist-board.png"), board)
    # OBJ UV origin at lower left, image row zero at far edge.
    verts = [
        (0, layout.working_width_m),
        (0, -outside),
        (layout.table_depth_m, -outside),
        (layout.table_depth_m, layout.working_width_m),
    ]
    obj = "".join(f"v {a} {b} 0.00006\n" for a, b in verts)
    (output / "table.obj").write_text(
        obj
        + "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n"
    )


def fit_reflectance(samples, output):
    with samples.open() as stream:
        measured = [r for r in csv.DictReader(stream) if r["center_error_px"]]
    if not measured or any(int(r["episode"]) % 10 for r in measured):
        raise ValueError("Use the disjoint calibration episode scanlines from --fit")

    def linear(rgb):
        srgb = rgb / 255
        return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    def values(surface, source):
        return np.array(
            [[float(r[f"{surface}_{c}_{source}"]) for c in "bgr"] for r in measured]
        )

    result = {"matched_scanlines": len(measured)}
    for surface in ("table", "tape"):
        ratio = linear(values(surface, "real")) / np.maximum(
            linear(values(surface, "sim")), 1e-4
        )
        result[surface + "_bgr"] = np.median(ratio, axis=0).clip(0.10, 1.5).tolist()
    (output / "reflectance.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=STATIONS)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/walkthroughs")
    parser.add_argument(
        "--neutral",
        action="store_true",
        help="Rebuild the uncalibrated atlas for a new reflectance fit",
    )
    parser.add_argument(
        "--fit-reflectance",
        type=Path,
        help="Fit linear gains from a neutral-atlas --fit measurement CSV",
    )
    args = parser.parse_args()
    output = ROOT / "assets/stations" / args.station
    if args.fit_reflectance:
        fit_reflectance(args.fit_reflectance, output)
    bake(args.station, args.source, output, neutral=args.neutral)
