"""Sample archived frames for manual segmentation without creating labels."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.geometry_samples import events
from scripts.occlusion.frames import FRAMES
from scripts.occlusion.masks import get

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "runs/cube-annotations"
SEED = 42


def sample(per_stream):
    timeline = events()
    rng = np.random.default_rng(SEED)
    by_stream = {}
    files = itertools.chain(
        sorted(FRAMES.glob("*.jpg")),
        sorted((ROOT / "runs/stereo/failures").glob("*-front.png")),
        sorted((ROOT / "runs/stereo/failures").glob("*-left_wrist.png")),
    )
    for file in files:
        name = file.stem if file.suffix == ".jpg" else "sort-" + file.stem
        task, episode, frame, camera = name.split("-")
        by_stream.setdefault((task, int(episode), camera), {})[int(frame)] = file

    rows = []
    for (task, episode, camera), entries in sorted(by_stream.items()):
        masks = get(task, episode, camera)
        fresh = []
        seen = set()
        for frame, file in sorted(entries.items()):
            if masks[frame][0]:
                continue
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest not in seen:
                fresh.append(frame)
                seen.add(digest)

        used = {}
        selected = tuple(k for k in ("left", "right") if (task, episode, k) in timeline)
        if camera == "left_wrist":
            selected = tuple(k for k in selected if k == "left")
        if camera in ("wrist", "right_wrist"):
            selected = tuple(k for k in selected if k == "right")
        centers = [timeline[task, episode, side][0] for side in selected]

        def pick(target, reason, candidates, used=used):
            remaining = [i for i in candidates if i not in used]
            if remaining and len(used) < per_stream:
                index = min(remaining, key=lambda i: abs(i - target))
                used[index] = reason

        pick(0, "Start", fresh)
        phase_cap = max(0, per_stream - 2)
        for offset in (-4, 20, 45):
            for center in centers:
                if len(used) >= phase_cap:
                    break
                near = [i for i in fresh if abs(i - (center + offset)) <= 18]
                pick(center + offset, "Manipulation", near)
        # Sample weak/missing color evidence near interaction when available.
        weak = [
            i
            for i in fresh
            if any(abs(i - t) <= 55 for t in centers)
            and any(
                a is None or a[0] < (350 if camera == "front" else 3500)
                for a in masks[i][1 : (2 if task == "lift" else 3)]
            )
        ]
        if weak:
            pick(int(rng.choice(weak)), "Weak color evidence", weak)
        pick(len(masks) - 1, "End", fresh)
        if fresh:
            for index in rng.permutation(fresh):
                pick(int(index), "Coverage sample", [int(index)])
                if len(used) >= per_stream:
                    break

        split = {1: "validation", 3: "evaluation"}.get(episode % 5, "development")
        for frame, reason in sorted(used.items()):
            rows.append(
                {
                    "id": f"{task}-{episode}-{frame}-{camera}",
                    "task": task,
                    "episode": episode,
                    "frame": frame,
                    "camera": camera,
                    "split": split,
                    "reason": reason,
                    "cubes": ["red"] if task == "lift" else ["red", "green"],
                    "source": str(entries[frame].relative_to(ROOT)),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-stream", type=int, default=6)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    file = DATA / "manifest.json"
    if file.exists():
        raise SystemExit(f"Existing manifest preserved at {file}")
    rows = sample(args.per_stream)
    with file.open("x") as stream:
        json.dump({"seed": SEED, "rows": rows}, stream)
    print(f"{len(rows)} frames in {file}")
