"""Rebuild reusable home materials from the two native movies and calibration frames.

All swatches are in 1:5 preview coordinates after applying MOV orientation.
No pilot 05 frames, arm poses or labels are used.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/home_copy"


def frame(folder, number, t):
    path = folder / f"IMG_018{number}.MOV"
    reader = cv.VideoCapture(str(path))
    try:
        reader.set(cv.CAP_PROP_POS_MSEC, t * 1000)
        ok, image = reader.read()
        if not ok or sorted(image.shape[:2]) != [2160, 3840]:
            raise ValueError(f"Expected original 4K footage at {path}, {t}s")
        return image
    finally:
        reader.release()


def sample(frame, quad, size=256):
    target = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    return cv.warpPerspective(
        frame, cv.getPerspectiveTransform(np.float32(quad) * 5, target), (size, size)
    )


def texture(name, image):
    if not cv.imwrite(str(OUT / (name + ".png")), np.clip(image, 0, 255).astype(np.uint8)):
        raise OSError(name)


def flatten(image, bgr, strength=1):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    detail = gray - cv.GaussianBlur(gray, (0, 0), 17)
    return np.array(bgr) + np.clip(detail * strength, -28, 28)[:, :, None]


def table():
    # Project empty tabletop to a 2 px/mm atlas, +X right, +Y up.
    empty = ROOT / "runs/home-copy/20261227-115226-254034"
    data = json.loads((empty / "layout.json").read_text())
    h = np.array(data["table_xy_to_raw_uv"])
    inv = np.array([[2, 0, 0], [0, -2, 800], [0, 0, 1]]) @ np.linalg.inv(h)
    img = cv.warpPerspective(
        cv.imread(str(empty / "raw.png")), inv, (1200, 1600), borderMode=cv.BORDER_REFLECT
    )
    # Extend the unobserved far lateral margins with plain laminate. Suppress
    # low-frequency baked shadows, retaining measured ink contours and scuffs.
    img[:275] = img[274:275]
    img[1325:] = img[1324:1325]
    img[:, :8] = img[:, 8:9]
    # Exclude the dark rear wall visible at the far corner.
    img[:, -32:] = img[:, -33:-32]
    base = np.percentile(img[280:1320:8, ::8], 60, axis=(0, 1))
    print("Empty table BGR", base)
    ink = cv.cvtColor(img, cv.COLOR_BGR2GRAY) < 125
    fields = img.copy()
    fields[ink] = base
    light = cv.resize(cv.GaussianBlur(cv.resize(fields, (120, 160)), (0, 0), 6), (1200, 1600))
    result = img.astype(float) + (base - light) * 0.80
    tape = cv.imread(str(OUT / "black_tape.png"), 0).astype(float)
    detail = np.tile(tape - tape.mean(), (7, 5))[:1600, :1200]
    result[ink] = img[ink] + detail[ink, None]
    # The unobserved table sides have no tape. Avoid reflected fiducials.
    result[:275] = base
    result[1325:] = base
    # Add only high frequency surface grain from a clear section of the video.
    grain = cv.resize(cv.imread(str(OUT / "laminate.png"), 0), (240, 240)).astype(float)
    result += np.tile(grain - grain.mean(), (7, 5))[:1600, :, None] * 0.6
    texture("table", result)
    # Side and rear room colors from the original setup, without laptop/operator.
    raw = cv.imread(str(empty / "raw.png"))
    texture("wall", cv.resize(raw[25:695, 1040:1260], (160, 480)))
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    tape = frame(args.movies, 2, 31)
    close = frame(args.movies, 2, 25)
    arm = frame(args.movies, 0, 71)
    group = frame(args.movies, 0, 11)
    texture("pcb", sample(tape, [(61, 205), (166, 202), (207, 306), (99, 318)]))
    texture(
        "pla",
        flatten(
            sample(arm, [(243, 221), (273, 218), (285, 339), (233, 341)]), [216, 232, 238], 2.2
        ),
    )
    texture(
        "servo",
        flatten(sample(tape, [(71, 115), (116, 117), (111, 190), (64, 187)]), [37, 34, 32], 1.6),
    )
    texture(
        "laminate",
        flatten(
            sample(close, [(139, 373), (197, 373), (196, 424), (139, 424)]), [208, 220, 229], 2
        ),
    )
    texture(
        "black_tape",
        flatten(sample(tape, [(42, 406), (207, 548), (183, 575), (19, 422)]), [48, 45, 46], 1.5),
    )
    wood = sample(arm, [(678, 210), (760, 212), (758, 420), (637, 424)])
    texture("floor", wood * 0.23 + np.array([77, 107, 133]))
    empty = cv.imread(str(ROOT / "runs/home-copy/20261227-115226-254034/raw.png"))
    texture("chair", cv.resize(empty[235:455, 80:167], (300, 300)))
    # Top swatches from both movies, normalized to the overhead color chart.
    swatches = {
        "red": (group, [(492, 247), (533, 241), (545, 278), (501, 285)], [51, 42, 197]),
        "blue": (tape, [(227, 568), (269, 520), (317, 560), (273, 609)], [143, 68, 35]),
        "green": (close, [(299, 405), (336, 423), (335, 468), (298, 445)], [75, 142, 58]),
        "yellow": (tape, [(325, 449), (361, 410), (412, 441), (375, 481)], [25, 193, 236]),
    }
    for name, (img, quad, color) in swatches.items():
        texture(name, flatten(sample(img, quad), color, 1.35))
    table()


if __name__ == "__main__":
    main()
