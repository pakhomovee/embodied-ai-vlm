"""Experimental fits for offline replay only. Never called by policy or hardware."""

import numpy as np


def apply_left_fit(env):
    """Apply the shared Sort fit before reset and camera construction."""
    left = env.station.arm.ta.left
    left.wrist_delta_gripper_mm = [7.50038, 28.66252, 61.09466]
    left.wrist_delta_optical_rotvec_deg = [2.39922, -6.94312, 0.27674]


def finger_edge(image):
    """Scan the outer left pad at reset. A background edge can confound this."""
    import cv2

    positions = []
    for y in (390, 410, 430, 450):
        profile = image[y - 3:y + 4].mean((0, 2))
        derivative = np.gradient(cv2.GaussianBlur(profile, (1, 25), 5).ravel())
        positions.append(int(np.argmin(derivative[25:182])) + 25)
    return positions


def visibility(frames, green):
    """Fraction of visible target color, including dark regions in wrist shadows."""
    b, g, r = np.moveaxis(frames.astype(np.int16), -1, 0)
    channel, other = (g, np.maximum(b, r)) if green else (r, np.maximum(b, g))
    mask = (channel > 25) & (channel - other > 15) & (channel > 1.4 * other)
    return mask.mean(axis=(1, 2))


def event_record(task, episode, side, color, interval, length, times, frames):
    """Annotate visual support separately from encoder and simulator signals."""
    start, end = interval or (None, None)
    support = exit_frame = None
    if interval:
        fraction = visibility(frames, color == "green")
        during = (times >= start) & (times <= end)
        support = round(float(np.mean(fraction[during] > .04)), 3)
        after = np.flatnonzero((times > end) & (times <= end + 18) & (fraction < .04))
        if len(after):
            exit_frame = int(times[after[0]])
    evidence = "no plateau" if not interval else "jaw only" if support < .8 else "jaw with visible color"
    return dict(task=task, episode=episode, side=side, object_color=color, jaw_start=start,
                last_plateau_sample=end, end_censored=int(end == length - 1),
                wrist_presence_fraction=support, first_low_visibility_after_interval=exit_frame,
                timing_evidence=evidence)


def main():
    """Regenerate wrist evidence using only real recordings and reviewed object IDs."""
    import csv
    from pathlib import Path

    import cv2

    from scripts.verify_ta_cameras import jaw_intervals, recording, replay

    directory = Path("experiments/records")
    with (directory / "ta-visual-labels.csv").open() as stream:
        labels = list(csv.DictReader(stream))
    rows = []
    for label in labels:
        task, episode = label["task"], int(label["episode"])
        data = replay.archive(task)
        state = np.stack(data["observation.state"][data["episode_index"] == episode])
        assert len(state) == int(label["frames"])
        # Preserve the original sampling grid so camera and timing audits agree.
        times = set(range(0, len(state), 6)) | {len(state)-1, len(state)-3, len(state)-6}
        original = list(jaw_intervals(state))
        for j, interval in enumerate(jaw_intervals(state, require_closing=True)):
            side = ("right", "left")[j]
            color = label["right_object"] if not j else "green"
            view = side + "_wrist" if task == "sort" else "wrist"
            selected = times.copy()
            if None in original:
                selected.update(range(len(state)))
            else:
                for t in original[j]:
                    selected.update(range(max(0, t-12), min(len(state), t+14)))
            images = recording(task, episode, view, selected, len(state))
            frames = np.stack([cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA)
                               for im in images.values()])
            rows.append(event_record(task, episode, side, color, interval, len(state),
                                     np.array(list(images)), frames))
    with (directory / "ta-jaw-events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
