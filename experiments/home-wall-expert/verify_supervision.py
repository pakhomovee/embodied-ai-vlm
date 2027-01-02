"""Smoke check the live camera and teacher pairing. No demonstration is exported."""

from argparse import ArgumentParser

import numpy as np

from environment import WallCopyTask, WallEnvConfig
from evidence import Recorder
from expert import Expert
from supervision import issue_one


def check(seed, controls, mode):
    if controls < 9:
        raise ValueError("test must cross the longest queue")
    rec = Recorder(poses=True)
    task = WallCopyTask(
        WallEnvConfig(seed, "extreme", (5, 1, 2), overrides={"delay": 8, "servo_ticks": 6}),
        recorder=rec,
        mode=mode,
    )
    expert = Expert()
    d = task.p.dynamics
    # Enter a nonempty history with a few ordinary control steps. There is
    # no label for them and no queue reset on takeover.
    for _ in range(3):
        v = task.state()
        task.step(v.action(v.last, False))
    first = task.i
    diffs = 0
    for j in range(controls):
        at = task.i
        history = task.pairs.copy()
        expected = task.feedback()
        tick = task.sim.tick
        allowed = j % 2 == 0
        pair = issue_one(task, expert, privileged=allowed, normalized=j % 4 == 0)
        if pair is None:
            raise RuntimeError(task.stop)
        obs = pair.observation
        keys = {"rgb", "state", "history", "exposure_tick", "delivery_tick", "control"}
        if allowed:
            keys.add("episode")
        assert set(obs) == keys
        assert obs["control"] == at and task.i == at + 1
        assert obs["rgb"].ndim == 4 and obs["rgb"].shape[0] == 2
        assert obs["delivery_tick"] == obs["exposure_tick"] + 13 <= tick
        assert obs["exposure_tick"] == (tick - 13) // 8 * 8
        np.testing.assert_array_equal(obs["history"], history)
        np.testing.assert_allclose(obs["state"][:6], expected, atol=2e-5)
        assert bool(obs["state"][6]) == bool(rec.c[at - 1]["close"])
        label = pair.target
        assert not label.arm.flags.writeable
        np.testing.assert_array_equal(label.arm, rec.c[at]["reported"])
        assert label.close == bool(rec.c[at]["close"])
        np.testing.assert_allclose(label.arm * d.gain + d.offset, rec.c[at]["issue"], atol=1e-9)
        if at >= 8:
            np.testing.assert_array_equal(rec.c[at - 8]["issue"], rec.c[at]["arrive"])
        diffs += int(not np.allclose(rec.c[at]["issue"], rec.c[at]["arrive"]))
        assert np.array_equal(
            np.bitwise_and.reduce(rec.t[8 * at : 8 * (at + 1)]["on"], axis=0),
            task.state().recent_support,
        )
    assert diffs > 0
    print(
        mode,
        "first takeover step",
        first,
        "verified decisions",
        controls,
        "different delayed targets",
        diffs,
        "images",
        obs["rgb"].shape,
    )
    records = rec.c[first : task.i]
    print(
        "close decisions",
        int(records["close"].sum()),
        "commands during confirmed-grip suppression",
        int(records["off"].sum()),
    )
    return rec.c[: task.i].copy(), rec.t[: task.score.ticks].copy()


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--seed", type=int, default=84855)
    cli.add_argument("-n", type=int, default=18)
    cli.add_argument("--both", action="store_true")
    args = cli.parse_args()
    a = check(args.seed, args.n, "deferred")
    if args.both:
        b = check(args.seed, args.n, "native")
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        print("Identical issued commands and physics records with both camera paths.")
