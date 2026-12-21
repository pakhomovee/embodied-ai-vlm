"""Measure a fixed grid from the shelf, then sample the wrist with stationary joint readings."""

import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .align_iphone import CAL, IPhone, LocalVideo, Registration, cameras
    from .calibrate_wrist import DEVICE, PITCH, find
else:
    from align_iphone import CAL, IPhone, LocalVideo, Registration, cameras
    from calibrate_wrist import DEVICE, PITCH, find


def floor_xy(uv, params):
    zoom, shift = params
    raw = (uv - [shift, 359.5 * (1 - zoom)]) / zoom
    rays = cv.undistortPoints(
        raw.reshape(-1, 1, 2), np.array(CAL["raw_K"], float), np.array(CAL["raw_distortion_k1_k2_p1_p2_k3"])
    ).reshape(-1, 2)
    T = np.array(CAL["camera_to_table_sapien_m"])
    origin = T[:3, 3] * 1000
    v = np.column_stack((np.ones(len(rays)), rays[:, 1], -rays[:, 0])) @ T[:3, :3].T
    return (origin - v * (origin[2] / v[:, 2:3]))[:, :2]


def measure_top():
    camera = IPhone("iPhone Camera")
    reg = Registration()
    boards = []
    end = time.monotonic() + 10
    last = -1
    try:
        while time.monotonic() < end and len(boards) < 6:
            latest = camera.latest
            if latest is None or latest[0] == last:
                time.sleep(0.01)
                continue
            last, frame = latest
            reg.update(frame, last)
            if not reg.valid:
                continue
            corners = find(frame)
            if corners is None:
                continue
            points = floor_xy(corners, reg.params)
            if points[0, 1] < points[-1, 1]:
                points = points[::-1]
            boards.append(points)
    finally:
        camera.close()
    if len(boards) < 6:
        raise ValueError(f"Only {len(boards)} full detections, edge lock {reg.valid}")
    xy = np.median(boards, axis=0)
    grid = xy.reshape(6, 9, 2)
    pitch = [float(np.median(np.linalg.norm(np.diff(grid, axis=i), axis=-1))) for i in [1, 0]]
    jitter = float(np.max(np.linalg.norm(boards - xy, axis=-1)))
    print("Center mm", xy.mean(0), "pitch", pitch, "max jitter", jitter)
    if max(abs(np.asarray(pitch) - PITCH)) > 0.8 or jitter > 2:
        raise ValueError("Check print scale, flatness and stability")
    return {"xy_mm": xy.tolist(), "pitch_mm": pitch, "max_jitter_mm": jitter}


def measure_wrist(port_name, out, seconds):
    from scservo_sdk import PacketHandler, PortHandler

    if __package__:
        from .measure_follower import SNAPSHOT, positions, verify
    else:
        from measure_follower import SNAPSHOT, positions, verify
    if cameras().count(DEVICE) != 1:
        raise RuntimeError("Need one USB wrist camera")
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    port, packet = PortHandler(port_name), PacketHandler(0)
    window = "SO-101    /    Wrist pose check    /    Read only"
    camera = None
    samples = []
    stable = []
    try:
        if not port.setBaudRate(1_000_000):
            raise OSError("Port unavailable")
        verify(packet, port, ref)
        camera = LocalVideo(DEVICE, 640, 480, "uyvy422")
        cv.namedWindow(window, cv.WINDOW_AUTOSIZE)
        start = time.monotonic()
        last = start
        with out.open("x", buffering=1) as stream:
            while time.monotonic() - start < seconds and len(samples) < 14:
                if not camera.thread.is_alive() or time.monotonic() - last > 10:
                    raise RuntimeError("No fresh wrist frames")
                q = positions(packet, port)
                before = time.monotonic()
                latest = camera.latest
                if latest is None or latest[0] == last or before - latest[0] > 0.1:
                    time.sleep(0.01)
                    continue
                last, frame = latest
                xy = find(frame)
                after = positions(packet, port)
                dt = time.monotonic() - before
                valid = xy is not None and np.min(np.minimum(xy, [639, 479] - xy)) > 4
                delta = np.max(np.abs(np.subtract(q, after)))
                if not valid or delta > 6 or dt > 0.3:
                    stable.clear()
                else:
                    if stable and (
                        np.max(np.abs(np.subtract(stable[0][1], q))) > 7
                        or np.median(np.linalg.norm(xy - stable[0][2], axis=1)) > 2.5
                    ):
                        stable.clear()
                    stable.append((last, q, xy))
                distinct = not any(np.max(abs(np.asarray(s["ticks"][:5]) - q[:5])) < 90 for s in samples)
                msg = "Show the entire grid above the fingers"
                color = (54, 188, 244)
                if stable and not distinct:
                    msg = "Saved. Change the viewing angle slightly."
                    color = (93, 230, 123)
                elif stable:
                    msg = "Grid seen. Hold still briefly."
                    if len(stable) >= 4 and last - stable[0][0] >= 0.38:
                        ticks = np.median([s[1] for s in stable], 0)
                        corners = np.median([s[2] for s in stable], 0)
                        row = {
                            "ticks": ticks.tolist(),
                            "xy_px": corners.tolist(),
                            "elapsed": last - start,
                            "hold_s": last - stable[0][0],
                            "count": len(stable),
                        }
                        samples.append(row)
                        stream.write(json.dumps(row) + "\n")
                        print("Captured", len(samples), ticks, flush=True)
                        stable.clear()
                        msg = "Saved. Change the viewing angle slightly."
                        color = (93, 230, 123)
                if len(stable) > 30:
                    stable = stable[-25:]
                im = np.full((614, 800, 3), (39, 30, 22), np.uint8)
                im[62:542, 80:720] = frame
                if xy is not None:
                    cv.drawChessboardCorners(im[62:542, 80:720], (9, 6), xy[:, None].copy(), True)
                cv.putText(
                    im,
                    f"WRIST    /    {len(samples)} saved",
                    (30, 39),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.82,
                    (250, 246, 236),
                    2,
                    cv.LINE_AA,
                )
                cv.putText(
                    im,
                    "Q  Stop      /      Numeric data only",
                    (418, 37),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (197, 192, 185),
                    1,
                    cv.LINE_AA,
                )
                cv.putText(im, msg, (32, 586), cv.FONT_HERSHEY_SIMPLEX, 0.77, color, 2, cv.LINE_AA)
                cv.imshow(window, im)
                if (
                    cv.waitKey(8) & 255 in (27, ord("q"), ord("Q"))
                    or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1
                ):
                    break
    except KeyboardInterrupt:
        print("Wrist sampling stopped.")
    finally:
        if port.is_open:
            port.closePort()
        if camera:
            camera.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wrist-port", help="Use wrist camera and read-only encoder samples")
    p.add_argument("--seconds", type=int, default=600)
    args = p.parse_args()
    cv.setNumThreads(3)
    if args.wrist_port:
        measure_wrist(args.wrist_port, args.out, args.seconds)
    else:
        result = measure_top()
        with args.out.open("x") as stream:
            json.dump(result, stream)
