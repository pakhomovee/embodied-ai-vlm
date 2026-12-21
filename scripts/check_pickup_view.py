"""Measure cubes and wrist edges at rest. No motion interface. Save numbers only."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from . import align_iphone as phone
    from .calibrate_wrist import DEVICE
    from .estimate_wrist_mount import rectify
    from .measure_follower import SNAPSHOT, positions, verify
else:
    import align_iphone as phone
    from calibrate_wrist import DEVICE
    from estimate_wrist_mount import rectify
    from measure_follower import SNAPSHOT, positions, verify

D = SNAPSHOT.parent
TARGETS = {"red": (250, 2), "green": (200, 52)}


def silhouette(im, color):
    b, g, r = cv.split(im.astype(np.int16))
    if color == "green":
        mask = (g - np.maximum(r, b) > np.maximum(16, 0.2 * g)) & (g > 48)
    else:
        mask = (r - np.maximum(g, b) > np.maximum(35, 0.34 * r)) & (r > 65)
    mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, w, h, area = stats[i]
    if min(x, y, im.shape[1] - x - w, im.shape[0] - y - h) < 4 or area < 900 or area > 65000:
        return None
    cells = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    c = max(cells, key=cv.contourArea)
    hull = cv.convexHull(c)
    if cv.contourArea(c) < 0.92 * cv.contourArea(hull):
        return None
    return {
        "center_px": centers[i].tolist(),
        "bounds_px": stats[i].tolist(),
        "outline_px": cv.approxPolyDP(c, 1.4, True)[:, 0].tolist(),
    }


def measure(top, wrist):
    detections = {}
    for color, target in TARGETS.items():
        check = phone.cube_check(top, color, target)
        hand = silhouette(wrist, color)
        if check.polygon is None or hand is None:
            continue
        xy = phone.table_xy(*check.polygon.mean(axis=0))
        if np.linalg.norm(np.subtract(target, xy)) > 40:
            continue
        detections[color] = {"table_mm": xy, "square_px": check.polygon.tolist(), **hand}
    return detections


def jaw_edges(views):
    # Sparse polylines from the gripper region only. Do not retain camera frames.
    gray = np.median([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in views], axis=0).astype(np.uint8)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 1.1), 16, 40, L2gradient=True)
    roi = np.zeros_like(edges)
    roi[258:479, 70:581] = edges[258:479, 70:581]
    paths = cv.findContours(roi, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    return [cv.approxPolyDP(c, 1.0, False)[:, 0].tolist() for c in paths if cv.arcLength(c, False) > 25]


def collect(port_name):
    from scservo_sdk import PacketHandler, PortHandler

    lens = json.loads((D.parent / "wrist.json").read_text())
    reference = json.loads(SNAPSHOT.read_text())["registers"]
    grid = phone.plane_map(14.5)
    reg = phone.Registration()
    if phone.cameras().count(DEVICE) != 1:
        raise RuntimeError("Need one USB wrist camera")
    rows, views = [], []
    with ExitStack() as stack:
        port, packet = PortHandler(port_name), PacketHandler(0)
        if not port.setBaudRate(1000000):
            raise OSError("USB unavailable")
        stack.callback(port.closePort)
        verify(packet, port, reference)
        initial = positions(packet, port)
        overhead = phone.IPhone("iPhone Camera")
        stack.callback(overhead.close)
        usb = phone.LocalVideo(DEVICE, 640, 480, "uyvy422")
        stack.callback(usb.close)
        start = time.monotonic()
        last_a = last_b = 0
        while time.monotonic() - start < 13 and len(rows) < 20:
            a, b = overhead.latest, usb.latest
            if (
                not a
                or not b
                or a[0] <= last_a
                or b[0] <= last_b
                or abs(a[0] - b[0]) > 0.06
                or time.monotonic() - min(a[0], b[0]) > 0.15
            ):
                time.sleep(0.005)
                continue
            last_a, last_b = a[0], b[0]
            reg.update(a[1], a[0])
            if not reg.valid:
                continue
            ticks = positions(packet, port)
            if np.max(np.abs(np.subtract(ticks, initial))) > 4:
                raise RuntimeError("Resting arm shifted. Discard sample.")
            frame = rectify(b[1], lens)
            cubes = measure(reg.warp(a[1], grid), frame)
            if "red" not in cubes:
                continue
            rows.append({"ticks": ticks, "skew_ms": 1000 * abs(a[0] - b[0]), "cubes": cubes})
            views.append(frame)
            time.sleep(0.03)
        verify(packet, port, reference)
        final = positions(packet, port)
    if len(rows) < 10 or np.max(np.abs(np.subtract(initial, final))) > 4:
        raise RuntimeError(f"Only {len(rows)} pairs or arm moved. Table registration {reg.valid}")
    return {
        "pairs": rows,
        "edges": jaw_edges(views),
        "after": final,
        "all_torque_off": True,
        "sent_commands": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", required=True)
    args = parser.parse_args()
    cv.setNumThreads(3)
    result = collect(args.port)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")
    print(
        len(result["pairs"]),
        "pairs,",
        len(result["edges"]),
        "edge curves, torque off",
        result["all_torque_off"],
    )
    for color in TARGETS:
        cubes = [row["cubes"][color] for row in result["pairs"] if color in row["cubes"]]
        if cubes:
            a = np.array([[*c["table_mm"], *c["center_px"], *c["bounds_px"]] for c in cubes])
            print(color, len(cubes), "median", np.median(a, 0).round(2), "spread", np.ptp(a, 0).round(2))
