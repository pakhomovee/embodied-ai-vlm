"""Render diagnostic video from isolated, physically simulated states.

The review camera never feeds the expert. The main simulation is independent of
this optional renderer, which is used only after the recorded run has stopped.
"""

import argparse

import cv2 as cv
import numpy as np
import sapien
from so101.simulator.home_copy import look_at

from params import EpisodeParams
from plant import create


def display(sim, q, p):
    sim.arm.set_qpos(q)
    for c, state in zip(sim.cubes, p, strict=True):
        c.pose = sapien.Pose(state[:3], state[3:])


def snapshot(sim):
    return sim.arm.get_qpos().copy(), np.asarray([np.r_[c.pose.p, c.pose.q] for c in sim.cubes])


def capture(seed, tier, shape, dst):
    from environment import WallCopyTask, WallEnvConfig
    from expert import VERSION
    from telemetry import Rollout

    w = WallCopyTask(WallEnvConfig(seed, tier, shape, regression=True))
    a = Rollout()
    q = []
    poses = []
    phase = []
    actions = []
    dwell = []
    while not w.done:
        s = w.state()
        u = a.act(s)
        if a.stop:
            break
        joint, p = snapshot(w.sim)
        q.append(joint)
        poses.append(p)
        phase.append(a.phase)
        dwell.append(w.score.dwell)
        actions.append(np.r_[u.arm, u.close])
        w.step(u, expert=True)
    joint, p = snapshot(w.sim)
    q.append(joint)
    poses.append(p)
    phase.append(a.phase)
    dwell.append(w.score.dwell)
    outcome = w.score.end or a.stop
    print(seed, tier, shape, w.i, w.score.ticks, outcome, a.failures)
    np.savez_compressed(
        dst,
        q=q,
        poses=poses,
        phase=phase,
        actions=actions,
        dwell=dwell,
        params=w.p.dumps(),
        version=VERSION,
        noise_seed=w.noise_seed,
        end=outcome,
        ticks=w.score.ticks,
    )
    return outcome


def camera(s, eye, target, focal=1140.0):
    c = s.views["overview"]
    c.entity.pose = look_at(eye, target)
    c.set_perspective_parameters(0.01, 3.0, focal, focal, c.width / 2, c.height / 2, 0)


def read(path, mode="wide"):
    data = np.load(path, allow_pickle=False)
    params = EpisodeParams.loads(str(data["params"]))
    s = create(params, "shadow")
    if mode == "wide":
        camera(s, [-0.120, -0.54, 0.357], [0.224, 0, 0.124], 1330.0)
    if mode == "front":
        camera(s, [0.024, -0.345, 0.184], [0.280, 0, 0.085], 1390.0)
    if mode == "rear":
        camera(s, [0.58, -0.42, 0.290], [0.261, 0, 0.092], 1230.0)
    if mode == "end":
        camera(s, [0.11, -0.36, 0.181], [0.295, 0, 0.091], 1775.0)
    return data, params, s


def previews(path, out):
    d, p, s = read(path)
    display(s, d["q"][-1], d["poses"][-1])
    for j, (eye, target, f) in enumerate(
        [
            ([-0.12, -0.54, 0.357], [0.224, 0, 0.124], 1330.0),
            ([0.024, -0.345, 0.184], [0.28, 0, 0.085], 1390.0),
            ([0.58, -0.42, 0.29], [0.261, 0, 0.092], 1230.0),
            ([0.11, -0.36, 0.181], [0.295, 0, 0.091], 1775.0),
            ([0.125, -0.055, 0.145], [0.25, 0, 0.085], 770.0),
        ]
    ):
        camera(s, eye, target, f)
        rgb = s.render("overview")
        cv.imwrite(str(out) + str(j) + ".jpg", cv.resize(rgb, (640, 425))[:, :, ::-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--shape", default="512")
    ap.add_argument("--tier", default="moderate")
    ap.add_argument("--preview")
    a = ap.parse_args()
    if a.seed is not None:
        capture(a.seed, a.tier, tuple(map(int, a.shape)), a.trace)
    if a.preview:
        previews(a.trace, a.preview)
