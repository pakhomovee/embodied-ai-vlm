"""Replay seed 3 with front-camera captures and check both Sort mappings."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from evaluate_lift_stack import (
    HEADLESS_SETUP,
    ROOT,
    TIMEOUT_SECONDS,
    renderer_environment,
)

CAPTURES = ROOT / "evaluation" / "sort_seed3"
CASES = [
    ("sort", "red", 3),
    ("sort", "green", 3),
    ("lift", "red", 2),
    ("stack", "red", 75),
]

CHILD = HEADLESS_SETUP + """
from evaluate_sort_localization import replay

raise SystemExit(replay(sys.argv[1], sys.argv[2], int(sys.argv[3])))
"""


def save_front(frame, name, *, mark=False):
    import cv2
    import numpy as np
    from vision import HALF, estimates

    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    if mark:
        for color in ("red", "green"):
            for x, y, _ in estimates(frame, color):
                center = tuple(np.rint(frame.project(np.array([x, y, HALF]))).astype(int))
                cv2.circle(image, center, 22, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.drawMarker(image, center, (0, 0, 0), cv2.MARKER_CROSS, 9, 1)
                cv2.putText(
                    image, color, (center[0] + 26, center[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA,
                )
    path = CAPTURES / name
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")
    print(f"Saved {path}")


def replay(task, color, seed):
    import simulation

    if task == "sort" and seed == 3:
        original_run = simulation.run

        def capture_run(io, task, color, mode):
            frame = io.view("front")
            if color == "red":
                save_front(frame, "front_before.png")
            save_front(frame, f"{color}_right_localized.png", mark=True)
            try:
                original_run(io, task, color, mode)
            finally:
                save_front(io.view("front"), f"{color}_right_after_policy.png")

        simulation.run = capture_run

    return 0 if simulation.simulate(task, color=color, seed=seed, display=False) else 2


def run_case(case, env, logs):
    task, color, seed = case
    log = logs / f"{task}-{color}-{seed}.log"
    with log.open("w", encoding="utf-8") as output:
        try:
            trial = subprocess.run(
                [sys.executable, "-u", "-c", CHILD, task, color, str(seed)],
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=TIMEOUT_SECONDS,
            )
            status = {0: "pass", 2: "fail"}.get(trial.returncode, "error")
        except subprocess.TimeoutExpired:
            status = "timeout"
    print(f"{task} {color} seed {seed} {status} ({log})", flush=True)
    return status


def main():
    CAPTURES.mkdir(parents=True, exist_ok=True)
    logs = Path(mkdtemp(prefix="sort-localization-"))
    print(f"Screenshots at {CAPTURES}\nLogs at {logs}", flush=True)
    with TemporaryDirectory(prefix="sort-localization-renderer-") as temp:
        env = renderer_environment(Path(temp))
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(lambda case: run_case(case, env, logs), CASES))
    print(f"{results.count('pass')}/{len(results)} passed")
    return int(any(result != "pass" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
