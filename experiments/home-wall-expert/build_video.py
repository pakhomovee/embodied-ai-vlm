"""Render a verified build with diagnostic labels from the recorded controls."""

import argparse
import json
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evidence import sha256, verify
from film import camera, display, read


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def panel(row, params, c, t, k, speed):
    im = Image.new("RGB", (1280, 156), "#0d2327")
    d = ImageDraw.Draw(im)
    light = "#e7f4ed"
    muted = "#a8c1be"
    hot = "#79e1bf"
    amber = "#ffc781"

    def label(at, message, size=17, color=light, bold=False):
        d.text(at, message, fill=color, font=font(size, bold))

    def col(x, key, value, subtitle, color=light):
        d.line((x - 17, 26, x - 17, 126), fill="#345356", width=2)
        label((x, 24), key, 16, muted, True)
        label((x, 54), value, 27, color, True)
        label((x, 101), subtitle, 16, muted)

    events = [evt for evt in row["events"] if evt[0] <= k]
    valid = [a for a in row["checks"] if a["t"] <= k]
    ids = valid[-1]["ids"] if valid else [-1] * params.n
    colors = dict(red="#e76d5c", blue="#79abfc", yellow="#ffd56e", green="#69cba1")
    for idx, (x, y) in enumerate(params.cells):
        a = 22 + x * 23
        b = 108 - y * 23
        active = ids[idx] >= 0 and not valid[-1]["issue"][idx]
        d.rounded_rectangle(
            (a, b, a + 20, b + 20),
            radius=3,
            fill=(colors[params.target[idx]] if active else "#183438"),
            width=2,
            outline=colors[params.target[idx]],
        )
    block = 35 + len(params.wall) * 23
    grade = {
        "moderate": "MODERATE",
        "strong": "STRONG",
        "large": "1.5× STRONG",
        "extreme": "2× STRONG",
    }[row["case"]["tier"] or ("strong" if max(row["motor"]["sigma"]) > 1 else "moderate")]
    label((block, 23), "SIMULATION   /   " + grade, 15, hot, True)
    state = c[min(k, len(c) - 1)]
    mode = state["phase"].decode()
    wording = {
        "launch": "Leave start",
        "transit": "Clear the wall",
        "approach": "Approach",
        "descend": "Reach cube",
        "close": "Close jaws",
        "secure": "Confirm grip",
        "lift": "Lift",
        "carry": "Carry",
        "lower": "Lower",
        "wait": "Check motion",
        "place": "Align",
        "withdraw": "Withdraw",
        "release": "Open jaws",
        "inspect": "Check wall",
        "stage": "Move to staging",
        "seat": "Align base",
        "putaside": "Set down",
        "finish": "Check stability",
        "recover": "Retry pickup",
        "level": "Level cube",
    }
    phase = wording.get(mode, mode)
    if k >= len(c):
        phase = "Wall stable"
    seconds = min(8 * k, len(t)) / 240
    label((block, 52), phase, 28, light, True)
    label(
        (block, 100), f"{seconds:.1f} / {params.horizon / 240:.0f} s    •    {speed}× replay", 16, muted
    )
    count = valid[-1]["count"] if valid else 0
    col(354, "WALL CHECK", f"{count} / {params.n}", "Valid cells")
    count = sum(e[2] == "recover" for e in events)
    col(521, "RETRIES", str(count), "This episode")
    off = bool(state["off"])
    col(
        691, "ARM JITTER", "Suppressed" if off else "Active", "Shared grasp rule", hot if off else amber
    )
    dwell = int(t[max(0, min(8 * k, len(t)) - 1)]["dwell"])
    col(
        948,
        "STABLE AND WITHDRAWN",
        f"{dwell / 240:.2f} / 3.00 s",
        "30 Hz control   •   240 Hz physics",
        hot if dwell >= 720 else light,
    )
    d.rectangle((0, 151, round(1279 * seconds / (params.horizon / 240)), 155), fill=hot)
    return np.asarray(im)


def build(path, idx, out, speed):
    row = next(
        r for r in map(json.loads, (path / "results.jsonl").read_text().splitlines()) if r["idx"] == idx
    )
    file = path / row["trace"]
    assert row["passed"] and sha256(file) == row["sha256"] and 1 <= speed <= 10
    data, p, sim = read(file)
    assert verify(data) == row["audit"]
    q, states, c, t = (data[k] for k in ("q", "poses", "controls", "ticks"))
    start = time.time()
    settle = max(0, len(c) - 110)
    frames = list(range(0, settle, speed)) + list(range(settle, len(c) + 1)) + [len(c)] * 36
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x1006",
            "-r",
            "30",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for j, k in enumerate(frames):
            display(sim, q[k], states[k])
            ratio = np.clip((k - settle + 160.0) / 220.0, 0.0, 1.0)
            f = ratio * ratio * (3.0 - 2.0 * ratio)
            origin = np.array([-0.126, -0.594, 0.399]) * (1 - f) + np.array([0.015, -0.325, 0.178]) * f
            destination = np.array([0.222, 0, 0.118]) * (1 - f) + np.array([0.289, 0.002, 0.083]) * f
            camera(sim, origin, destination, 1305.0 + 140 * f)
            image = sim.render("overview")
            note = panel(row, p, c, t, k, speed if k < settle else 1)
            proc.stdin.write(image.tobytes())
            proc.stdin.write(note.tobytes())
            if k == len(c):
                cv.imwrite(str(out.with_suffix(".png")), np.vstack((image, note))[:, :, ::-1])
            if j % 150 == 0:
                print(j, len(frames), round(time.time() - start, 1))
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("idx", type=int)
    cli.add_argument("file", type=Path)
    cli.add_argument("--speed", type=int, default=5)
    a = cli.parse_args()
    build(a.folder, a.idx, a.file, a.speed)
