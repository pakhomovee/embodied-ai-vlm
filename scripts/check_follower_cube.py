"""Stationary two-camera cube test with read-only joint measurements."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .align_iphone import Guide, IPhone, LocalVideo, table_xy
    from .calibrate_wrist import DEVICE, cameras
    from .estimate_wrist_mount import rectify
    from .measure_follower import SNAPSHOT, positions, verify
    from .verify_follower_pose import OUT
else:
    from align_iphone import Guide, IPhone, LocalVideo, table_xy
    from calibrate_wrist import DEVICE, cameras
    from estimate_wrist_mount import rectify
    from measure_follower import SNAPSHOT, positions, verify
    from verify_follower_pose import OUT


def collect(port_name, lens, output):
    from scservo_sdk import PacketHandler, PortHandler

    if cameras().count(DEVICE) != 1:
        raise RuntimeError("Missing or duplicate USB wrist camera")
    guide = Guide(mode="Lift")
    rows = []
    with ExitStack() as stack:
        port = PortHandler(port_name)
        packet = PacketHandler(0)
        if not port.setBaudRate(1_000_000):
            raise OSError("Port unavailable")
        stack.callback(port.closePort)
        verify(packet, port, json.loads(SNAPSHOT.read_text())["registers"])
        phone = IPhone("iPhone Camera")
        stack.callback(phone.close)
        wrist = LocalVideo(DEVICE, 640, 480, "uyvy422")
        stack.callback(wrist.close)
        start = time.monotonic()
        prev = -1
        while time.monotonic() - start < 13 and len(rows) < 20:
            top, hand = phone.latest, wrist.latest
            if (
                not top
                or not hand
                or top[0] == prev
                or abs(top[0] - hand[0]) > 0.09
                or time.monotonic() - min(top[0], hand[0]) > 0.18
            ):
                time.sleep(0.005)
                continue
            prev = top[0]
            guide.update(top[1], top[0])
            if not guide.reg.valid:
                continue
            before = time.monotonic()
            q = positions(packet, port)
            j = [before - start, 1000 * (time.monotonic() - before), *q]
            c = guide.results["red"]
            if c.polygon is None:
                continue
            d, l = table_xy(*np.mean(c.polygon, 0))
            im = rectify(hand[1], lens)
            b, g, r = cv.split(im.astype("int16"))
            mask = (r - np.maximum(g, b) > np.maximum(r * 0.34, 35)).astype("uint8")
            n, _, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
            if n < 2:
                continue
            idx = 1 + np.argmax(stats[1:, 4])
            x, y, w, h, area = stats[idx]
            if area < 900 or x < 4 or y < 4 or x + w >= 636 or y + h >= 476:
                continue
            rows.append([*j, 1000 * abs(top[0] - hand[0]), d, l, *centers[idx], *stats[idx]])
    if len(rows) < 10:
        raise ValueError(f"Only {len(rows)} valid frames. Check both cameras for a fully visible red cube.")
    a = np.array(rows)
    print("sample count", len(rows), "median", np.median(a, 0).round(2), "spread", np.ptp(a, 0).round(2))
    if np.max(np.ptp(a[:, 2:8], 0)) > 6 or np.max(np.ptp(a[:, 9:13], 0)) > 4:
        raise ValueError("Movement detected")
    with output.open("x") as stream:
        np.savetxt(stream, a, delimiter=",", fmt="%.5f")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", required=True)
    args = p.parse_args()
    cv.setNumThreads(3)
    collect(args.port, json.loads((OUT / "wrist.json").read_text()), args.out)
