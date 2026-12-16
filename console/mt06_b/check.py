"""Check both v2 unit modes with the same eleven real observations per task."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def action(policy, state, images, task):
    return policy.get_action(
        {"state": state, "images": images, "task": {"prompt": task.prompt}}
    ).reshape(-1, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path, help="Extracted robot_console directory")
    parser.add_argument(
        "submission",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("dummy_eval.py"),
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.console.resolve() / "scripts"))
    from robot_console import JOINTS, TASKS, PolicyFileAdapter, normalized_scale

    for name, task in TASKS.items():
        path = ROOT / "dataset/lerobot-v3/real" / name
        states = (
            duckdb.read_parquet(str(path / "data/*/*.parquet"))
            .filter("episode_index=0 AND frame_index<11")
            .order("frame_index")
            .select('"observation.state"')
            .fetchall()
        )
        assert len(states) == 11
        streams = {}
        for view in task.camera_roles:
            video = path / f"videos/observation.images.{view}/chunk-000/file-000.mp4"
            cap = cv2.VideoCapture(str(video))
            try:
                frames = []
                for _ in states:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {video}")
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                streams[view] = frames
            finally:
                cap.release()
        scales = {}
        for arm in task.homes:
            side = arm.removesuffix("_arm")
            profile = json.loads(
                (
                    ROOT
                    / "guidance/track1_details/track1_reference_scripts/calibration/robot_joints"
                    / f"eai-robot-bi-follower_{side}.json"
                ).read_text()
            )
            scales[arm] = normalized_scale(
                [profile[j]["range_max"] - profile[j]["range_min"] for j in JOINTS[:5]]
            )

        policies = [PolicyFileAdapter(args.submission.resolve()) for _ in range(2)]
        for native, policy in enumerate(policies):
            policy.reset(name, normalized=bool(native))
            if native and name != "lift":
                policy.set_normalized_scales(scales)
        errors = []
        for i, (values,) in enumerate(states):
            images = {v: frames[i] for v, frames in streams.items()}
            rows = np.array(values, np.float32).reshape(-1, 6)
            normalized = dict(zip(task.homes, rows, strict=True))
            degrees = {}
            for arm, q in normalized.items():
                span = np.rint(scales[arm][:5] * 4095 * 200 / 360)
                ticks = np.rint((q[:5].astype(float) + 100) * span / 200)
                degrees[arm] = np.r_[(ticks - span / 2) * 360 / 4095, q[5]].astype(
                    np.float32
                )

            reference = action(policies[0], degrees, images, task)
            result = action(policies[1], normalized, images, task) * np.stack(
                list(scales.values())
            )
            np.testing.assert_allclose(reference, result, atol=2e-5, rtol=0)
            errors.append(float(np.max(abs(reference - result))))
        print(name, len(states), "steps, max degree/percent error", max(errors))


if __name__ == "__main__":
    main()
