"""Run the real 240 Hz score state machine on stored simulation measurements."""

from hashlib import sha256
from types import SimpleNamespace
import numpy as np

from results import HERE, SLOTS, REFERENCE, summarize
from scoring import Block, Score, Evidence


class RecordedBlock:
    quiet = Block.quiet

    def __init__(self):
        self.body = SimpleNamespace()
        self.pose = SimpleNamespace()

    def low(self):
        return self.height

    def velocity(self, motion):
        self.body.linear_velocity = motion[:3]
        self.body.angular_velocity = motion[3:]


def replay(archive, i, task):
    red = RecordedBlock()
    green = RecordedBlock() if task == "stack" else None
    flags = np.unpackbits(archive[f"f{i}"][:, None], axis=1, count=5)
    heights = archive[f"z{i}"]
    measures = archive[("v" if green else "p") + str(i)]
    j = 0
    score = Score()
    for row, height in zip(flags, heights, strict=True):
        if score.done:
            raise ValueError(f"Extra ticks in slot {i}")
        e = Evidence()
        e.grip, e.green_table, e.on_green, e.red_clear, e.green_clear = map(bool, row)
        red.height = height
        if green is None and e.grip and red.low() >= 0.05:
            red.pose.p, red.pose.q = measures[j, :3], measures[j, 3:]
            j += 1
        if green is not None and e.tower and e.red_clear and e.green_clear:
            red.velocity(measures[j, :6])
            green.velocity(measures[j, 6:])
            j += 1
        score.step(e, red, green)
    if not score.done or j != len(measures):
        raise ValueError(f"Incomplete measurements for slot {i}")
    return dict(
        ok=score.won,
        ticks=score.ticks,
        dwell=score.best,
        grasp=score.first_grasp,
        lift=score.first_lift,
        placement=score.first_placement,
    )


def main():
    path = HERE / "evidence.npz"
    if sha256(path.read_bytes()).hexdigest() != REFERENCE["evidence_sha256"]:
        raise ValueError("Reference measurements have changed")
    with np.load(path, allow_pickle=False) as archive:
        records = {
            i: replay(archive, i, slot["case"]["task"]) for i, slot in enumerate(SLOTS)
        }
    # No reference outcome or dwell counter enters replay.
    summarize(records)
    for i, record in records.items():
        if record != REFERENCE["episodes"][i]:
            raise ValueError(f"Reference mismatch in slot {i}: {record}")
    print("All 90 recorded trajectories matched, including timing and longest dwell.")


if __name__ == "__main__":
    main()
