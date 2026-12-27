"""Five reproducible calibration trials. Capture each stream on its own clock."""

import json
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime

import cv2 as cv
import numpy as np

from .align_iphone import ffmpeg
from .home_copy_setup import SUPPLY, box, project, register, squares


@dataclass(frozen=True)
class Trial:
    name: str
    instruction: str
    color: str = ""
    source: tuple = ()
    destination: tuple = ()


TRIALS = (
    Trial("Free motion", "Clear all cubes. Small pan, lift and jaw motions in free space."),
    Trial("Left outer", "Lift red, pause 2 s, then place between white strips.", "red", SUPPLY[1], SUPPLY[0]),
    Trial("Right inner", "Lift green, pause 2 s, then place between white strips.", "green", SUPPLY[5], SUPPLY[4]),
    Trial("Left inner", "Lift yellow, pause 2 s, then place between white strips.", "yellow", SUPPLY[2], SUPPLY[3]),
    Trial("Right outer", "Lift blue, pause 2 s, then place between white strips.", "blue", SUPPLY[6], SUPPLY[7]),
)
COLORS = dict(red=(40, 45, 220), green=(50, 165, 40), blue=(190, 75, 35), yellow=(25, 210, 230))
SIZES = dict(phone=(1280, 720), wrist=(640, 480))


def drop_strips(trial):
    """Centers 23 mm each side give a 36 mm gap around the 29 mm cube."""
    if not trial.destination:
        return []
    x, y = trial.destination
    return [box((x + offset, y), 10, 30) for offset in (-23, 23)]


def locate(frame, reference):
    """Match the five black marks after a modest reseat, excluding colored cubes."""
    found = squares(frame)
    if len(found) < 5:
        raise ValueError("Show all five black markers")
    bgr = np.array([frame[round(y), round(x)] for x, y in found], dtype=int)
    black = found[(bgr.max(axis=1) < 130) & (np.ptp(bgr, axis=1) < 45)]
    if len(black) < 5:
        raise ValueError("Check marks and lighting")
    # Permit a common shift larger than the distance to the nearest cube.
    fits = []
    for shift in black - reference[0]:
        dist = np.linalg.norm(black[None] - (reference + shift)[:, None], axis=2)
        p = black[dist.argmin(axis=1)]
        if dist.min(axis=1).max() > 85 or len(np.unique(p, axis=0)) < 5:
            continue
        try:
            h, error, margin, span, advice = register(p)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if advice == "Plane checks OK":
            fits.append((np.linalg.norm(p - reference), p, h, float(error)))
    if not fits:
        raise ValueError("Refit phone to the five marks in Home Copy Setup")
    return min(fits, key=lambda fit: fit[0])[1:]


def placement(frame, h, trial):
    """Color centroid for setup feedback only. Projected tops have parallax."""
    if not trial.color:
        return None
    target = project(h, [trial.source])[0]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    hue, sat, val = cv.split(hsv)
    mask = {
        "red": (hue < 10) | (hue > 168),
        "green": (hue >= 36) & (hue < 92),
        "blue": (hue >= 94) & (hue < 140),
        "yellow": (hue >= 16) & (hue < 36),
    }[trial.color]
    count, _, stats, centers = cv.connectedComponentsWithStats(
        (mask & (sat > 85) & (val > 45)).astype(np.uint8)
    )
    candidates = [i for i in range(1, count) if 300 < stats[i, 4] < 5500]
    if not candidates:
        return None
    index = min(candidates, key=lambda i: np.linalg.norm(centers[i] - target))
    uv = centers[index]
    xy = project(np.linalg.inv(h), [uv])[0]
    return dict(
        uv=uv.tolist(), apparent_xy_mm=xy.tolist(), offset_mm=float(np.linalg.norm(xy - trial.source))
    )


MAX_KBPS = {"phone": 3000, "wrist": 1500}


def video_encoder(path, name):
    width, height = SIZES[name]
    rate = f"{MAX_KBPS[name]}k"
    return subprocess.Popen(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
         "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
         "-framerate", "30", "-i", "pipe:0", "-an", "-filter_threads", "1",
         "-c:v", "libx264", "-threads:v", "2", "-preset", "veryfast", "-tune", "zerolatency",
         "-crf", "19", "-maxrate", rate, "-bufsize", rate, "-g", "30",
         "-pix_fmt", "yuv420p", "-n", str(path / f"{name}.mp4")],
        stdin=subprocess.PIPE,
    )


class Take:
    """Independent native-size H.264 streams, with per-frame receipt timestamps."""

    def __init__(self, root, index, mode, meta):
        self.path = root / f"{index + 1:02d}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        self.path.mkdir(parents=True)
        self.meta = dict(
            mode=mode,
            video=dict(codec="H.264", max_kbps=MAX_KBPS, sizes=SIZES),
            trial=asdict(TRIALS[index]),
            number=index + 1,
            clock="seconds since start, monotonic host receipt",
            **meta,
        )
        self.file = self.path / "episode.json"
        self.buffer = queue.Queue(maxsize=16)
        self.error = ""
        self.stamps = {key: [] for key in SIZES}
        self.controls = (self.path / "controls.jsonl").open("x", buffering=1)
        self.start = time.monotonic()
        self.meta.update(monotonic_start=self.start, unix_start=time.time(), outcome="incomplete")
        self.save()
        self.thread = threading.Thread(target=self.encode)
        self.thread.start()

    def save(self):
        temp = self.file.with_suffix(".tmp")
        temp.write_text(json.dumps(self.meta, indent=2, allow_nan=False) + "\n")
        temp.replace(self.file)

    def push(self, camera, stamp, frame):
        if stamp < self.start:
            return
        try:
            self.buffer.put_nowait((camera, stamp - self.start, frame))
        except queue.Full:
            self.error = "Recording queue full"

    def log(self, **row):
        self.controls.write(
            json.dumps(dict(t=time.monotonic() - self.start, **row), allow_nan=False) + "\n"
        )

    def encode(self):
        writers = {}
        try:
            for name in SIZES:
                writers[name] = video_encoder(self.path, name)
            with (self.path / "frames.jsonl").open("x", buffering=1) as stream:
                while True:
                    item = self.buffer.get()
                    if item is None:
                        break
                    name, t, frame = item
                    stamps = self.stamps[name]
                    if frame.shape != (*SIZES[name][::-1], 3):
                        raise ValueError("Wrong video dimensions")
                    writers[name].stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
                    stream.write(json.dumps(dict(camera=name, frame=len(stamps), t=t)) + "\n")
                    stamps.append(t)
        except Exception as exc:
            self.error = str(exc)
        finally:
            for name, writer in writers.items():
                try:
                    writer.stdin.close()
                except OSError as exc:
                    self.error = str(exc)
                try:
                    if writer.wait(timeout=5):
                        self.error = self.error or f"{name} encoder failed"
                except subprocess.TimeoutExpired:
                    writer.kill()
                    writer.wait()
                    self.error = f"{name} encoder stalled"

    def finish(self, outcome, reason=""):
        self.controls.close()
        while self.thread.is_alive():
            try:
                self.buffer.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        stats = {}
        for name, stamps in self.stamps.items():
            cap = cv.VideoCapture(str(self.path / f"{name}.mp4"))
            encoded = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
            cap.release()
            if encoded != len(stamps) or not stamps:
                self.error = self.error or f"{name} frame count mismatch"
            stats[name] = dict(
                frames=len(stamps), encoded=encoded,
                bytes=(self.path / f"{name}.mp4").stat().st_size if (self.path / f"{name}.mp4").exists() else 0,
                max_gap_s=max(np.diff(stamps), default=0.0)
            )
        self.meta.update(
            outcome="incomplete" if self.error else outcome, reason=self.error or reason, streams=stats
        )
        self.save()


def space_ok(root):
    return shutil.disk_usage(root).free > 1_000_000_000
