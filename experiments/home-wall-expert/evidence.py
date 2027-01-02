"""Compact reproducible controller evidence. These files are private to evaluation.

A trace retains the actual issued commands, disturbance application evidence,
native servo responses, 240 Hz contact/score counters and optionally every
control pose. The instructor observes none of the trace-only fields.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dwell import SAMPLE, verify_interval
from params import EpisodeParams, rng
from scoring import DWELL, IMPULSE, TABLE_BIT


def plain(o):
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def dumps(o):
    return json.dumps(o, default=plain, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Recorder:
    def __init__(self, poses=False):
        self.poses = poses
        self.phase = "unknown"
        self.body = -1
        self.cell = -1

    def reset(self, w):
        n = w.p.horizon // 8
        self.start = float(w.jaw_target)
        self.lateral = []
        self.interval = np.empty(DWELL, dtype=SAMPLE)
        self.c = np.empty(
            n,
            dtype=[
                ("reported", "f8", (5,)),
                ("close", "u1"),
                ("issue", "f8", (5,)),
                ("arrive", "f8", (5,)),
                ("off", "u1"),
                ("delivered", "f8", (6,)),
                ("sense", "f4", (6,)),
                ("physical", "f4", (6,)),
                ("servo", "f4", (6,)),
                ("phase", "S18"),
                ("body", "i1"),
                ("cell", "i1"),
            ],
        )
        self.t = np.empty(
            n * 8,
            dtype=[
                ("grip", "i1"),
                ("on", "u4", (8,)),
                ("load_chain", "u4", (8,)),
                ("hit", "u4"),
                ("quiet", "u1"),
                ("away", "u1"),
                ("site", "u1"),
                ("opposed", "f4", (2,)),
                ("max_load", "f4"),
                ("hand_table", "u1"),
                ("suppressed", "u1"),
                ("earned", "u1"),
                ("dwell", "u2"),
                ("ref", "f4"),
            ],
        )
        if self.poses:
            self.body_poses = np.empty((n + 1, len(w.sim.cubes), 7), np.float32)
            self.arm = np.empty((n + 1, 7), np.float32)
            self.snapshot(w, 0)

    def snapshot(self, w, k):
        self.arm[k] = w.sim.arm.get_qpos()
        for j, cube in enumerate(w.sim.cubes):
            p = cube.pose
            self.body_poses[k, j, :3] = p.p
            self.body_poses[k, j, 3:] = p.q

    def control(self, w, request, issued, arriving, off, cmd):
        self.c[w.i] = (
            request,
            w.close,
            issued,
            arriving,
            off,
            cmd,
            w.feedback(),
            w.sim.state,
            w.sim.servo.command,
            self.phase.encode(),
            self.body,
            self.cell,
        )
        if self.poses and w.i:
            self.snapshot(w, w.i)

    def tick(self, w):
        e = w.e
        g = w.motor.gate
        if w.score.dwell and not (w.score.end and w.score.end not in ("success", "timeout")):
            self.interval[w.score.dwell - 1] = (
                e.pos[:8],
                e.rot[:8],
                e.vel[:8],
                e.spin[:8],
                e.close_by[:8],
            )
        if e.lateral:
            self.lateral.extend(
                (w.score.ticks, i, j, load) for (i, j), load in sorted(e.lateral.items())
            )
        close = quiet = site = 0
        for i in range(8):
            if e.quiet[i]:
                quiet |= 1 << i
            if e.close_by[i] > 32:
                close |= 1 << i
            if abs(e.pos[i, 0] - g.x) < 23 and abs(e.pos[i, 1] - g.y) < 14.5 * g.w + 12:
                site |= 1 << i
        self.t[w.score.ticks - 1] = (
            e.grip,
            e.on[:8],
            e.loaded_on[:8],
            e.touched,
            quiet,
            close,
            site,
            e.load[e.grip] if e.grip >= 0 else (0.0, 0.0),
            e.load.max() * 240,
            e.hand_table,
            g.suppressed,
            w.score.grasped,
            w.score.dwell,
            w.score.ref_max,
        )

    def data(self, w, meta=None):
        ret = dict(
            lateral_contacts=np.array(
                self.lateral, dtype=[("tick", "i4"), ("a", "u1"), ("b", "u1"), ("impulse", "f4")]
            ),
            params=w.p.dumps(),
            controls=self.c[: w.i],
            ticks=self.t[: w.score.ticks],
            description=dumps(
                dict(
                    extra=meta or {},
                    noise_seed=w.noise_seed,
                    motor_tail=w.motor.tail,
                    clock=w.score.ticks,
                    end=w.score.end or w.stop or "incomplete",
                    initial_jaw=self.start,
                    lo=w.lo,
                    hi=w.hi,
                    cap=w.cap,
                    lower=w.lower,
                    upper=w.upper,
                    closed=w.closed,
                    opened=w.open,
                    jstep=w.jstep,
                    gate=w.motor.gate.events,
                    first=w.score.first_grasp,
                    settled=w.score.start,
                    final=w.e.pos,
                    best=w.score.best,
                    tol=vars(w.score.g.tol),
                )
            ),
        )
        if w.score.end == "success":
            ret["final_interval"] = self.interval.copy()
        if self.poses:
            self.snapshot(w, w.i)
            ret.update(q=self.arm[: w.i + 1], poses=self.body_poses[: w.i + 1])
        return ret

    def save(self, path, w, extra=None):
        path = Path(path)
        with path.open("xb") as f:
            np.savez_compressed(f, **self.data(w, extra))
        return sha256(path)


def verify(archive):
    """Reconstruct the wrapper and gate without calling the simulator or controller."""
    d = json.loads(str(archive["description"]))
    p = EpisodeParams.loads(str(archive["params"]))
    a = archive["controls"]
    t = archive["ticks"]
    m = p.dynamics
    n = len(a)
    assert 0 < n <= p.horizon // 8
    assert (len(t) + 7) // 8 == n and len(t) == d["clock"] <= p.horizon
    initial = np.asarray(p.layout.start[:5]) * m.gain + m.offset
    issue = (a["reported"] * m.gain + m.offset).clip(d["lower"], d["upper"])
    np.testing.assert_allclose(a["issue"], issue, rtol=0, atol=1e-9)
    previous = np.vstack([a["physical"][0, :5].clip(d["lower"], d["upper"]), issue[:-1]])
    assert (abs(issue - previous) <= np.array(d["cap"]) + 1e-5).all()
    delayed = np.vstack([np.tile(initial, (m.delay, 1)), issue])[:n]
    np.testing.assert_allclose(a["arrive"], delayed, rtol=0, atol=1e-9)
    intended = np.where(a["close"], d["closed"], d["opened"])
    previous = np.r_[d["initial_jaw"], a["delivered"][:-1, 5]]
    jaw = previous + np.clip(intended - previous, -d["jstep"], d["jstep"])
    np.testing.assert_allclose(jaw, a["delivered"][:, 5], atol=1e-9, rtol=0)
    raw = rng(d["noise_seed"], 27).normal(size=(n, 5)) * m.sigma
    if d.get("motor_tail") is not None:
        step, seed = d["motor_tail"]
        if step < n:
            raw[step:] = rng(seed, 27).normal(size=raw[step:].shape) * m.sigma
    if m.rho:
        for i in range(1, n):
            raw[i] = m.rho * raw[i - 1] + (1 - m.rho**2) ** 0.5 * raw[i]
    active = -1
    lost = 0
    quiet = 0
    run = 0
    last = -1
    gate = []
    support_key = "load_chain" if "load_chain" in t.dtype.names else "on"
    for i, row in enumerate(t):
        k = int(row["grip"])
        run = (run + 1 if k == last else 1) if k >= 0 else 0
        last = k
        if k >= 0:
            assert min(row["opposed"]) > IMPULSE
        if run >= 8 and k != active:
            active = k
            lost = quiet = 0
            gate.append((i + 1, k))
        if active >= 0:
            if k == active:
                lost = quiet = 0
            else:
                lost += 1
            if lost >= 8:
                bits = int(row[support_key][active])
                for _ in range(8):
                    if bits == 0 or bits & TABLE_BIT:
                        break
                    j = (bits & -bits).bit_length() - 1
                    bits = int(row[support_key][j]) if j < 8 else 0
                mask = 1 << active
                quiet = (
                    quiet + 1
                    if (int(row["away"]) & int(row["quiet"]) & mask) and not (int(row["hit"]) & mask)
                    else 0
                )
                if (
                    not (int(row["site"]) & mask and bits & TABLE_BIT)
                    or quiet >= 24
                    or lost >= 312
                    or k >= 0
                    or int(row["hit"]) & (255 ^ mask)
                ):
                    gate.append((i + 1, active))
                    active = -1
                    lost = quiet = 0
        assert bool(row["suppressed"]) == (active >= 0), ("gate", i)
    assert gate == [(s, k) for s, k, _ in d["gate"]]
    off = np.r_[False, t["suppressed"][7::8]][:n].astype(bool)
    np.testing.assert_array_equal(a["off"], off)
    expected = (delayed + m.bias + raw * (~off[:, None])).clip(d["lo"], d["hi"])
    np.testing.assert_allclose(expected, a["delivered"][:, :5], atol=2e-10, rtol=0)
    feedback = (a["physical"][:, :5] - m.offset) / m.gain + rng(d["noise_seed"], 28).normal(
        size=(n, 5)
    ) * m.readout_sigma
    np.testing.assert_allclose(feedback, a["sense"][:, :5], atol=2e-5, rtol=0)
    assert int(max(t["dwell"])) == d["best"]
    ok = d["end"] == "success"
    assert ok == (int(t["dwell"][-1]) == DWELL)
    assert np.all(t["dwell"][:-1] < DWELL)
    if ok:
        final = t[-DWELL:]
        if "final_interval" in archive:
            verify_interval(p, archive["final_interval"], final, d["tol"])
        assert not np.any(final["hit"] & 255)
        assert final["ref"].max() <= 10.0
        assert all(int(mask).bit_count() >= p.n for mask in final["earned"])
        np.testing.assert_array_equal(final["dwell"], np.arange(1, DWELL + 1))
        # Independently recover the final one-to-one assignment.
        pos = np.asarray(d["final"])
        ids = np.argmin(np.linalg.norm(p.sites()[:, None] - pos[None, :8], axis=2), axis=1)
        assert len(set(ids)) == p.n
        assert [p.colors[i] for i in ids] == list(p.target)
        for j, (_, z) in enumerate(p.cells):
            b = int(ids[j])
            assert np.all(final["on"][:, b] & (1 << int(ids[j - 1]) if z else TABLE_BIT))
            assert np.all(final["quiet"] & (1 << b))
            assert np.all(final["earned"] & (1 << b))
            assert np.linalg.norm(pos[b, :2] - p.sites()[j, :2]) <= d["tol"]["grid"]
    if d["end"] == "timeout":
        assert len(t) == p.horizon
    return dict(
        controls=n, ticks=len(t), gate_transitions=len(gate), suppressed=int(sum(off)), end=d["end"]
    )


def play_prefix(w, r, controls, extra, limit):
    """Replay every ordinary action and any explicit fixture until handoff."""
    from environment import Action

    locks = []
    for i, u in enumerate(controls[:limit]):
        for tick, j, force in extra.get("pulses", []):
            if tick == i:
                b = w.contacts.bodies[j]
                b.add_force_at_point(force, b.entity.pose.p, mode="impulse")
        for start, stop, indices in extra.get("locks", []):
            if start == i:
                for k in indices:
                    j = w.sim.joints[k]
                    pos = w.sim.arm.get_qpos()[k]
                    locks.append((j, j.get_limits().copy()))
                    j.set_limits([[pos - 0.0005, pos + 0.0005]])
            if stop == i:
                for j, limits in locks:
                    j.set_limits(limits)
                locks.clear()
        r.phase = u["phase"].decode()
        r.body = int(u["body"])
        r.cell = int(u["cell"])
        w.step(Action(u["reported"], bool(u["close"])), expert=True)
    for joint, limits in locks:
        joint.set_limits(limits)


def compare_contacts(got, expected):
    """SAPIEN may enumerate simultaneous contacts in either order.

    Preserve time order, exact impulses and multiplicity. Sort only by the
    recorded time and body IDs. No change to impulse summation is allowed.
    """
    for events in (got, expected):
        if np.any(events["tick"][1:] < events["tick"][:-1]):
            raise AssertionError("contact ticks out of order")

    def ordered(a):
        return a[np.lexsort((a["b"], a["a"], a["tick"]))]

    np.testing.assert_array_equal(ordered(got), ordered(expected), err_msg="lateral_contacts")


def replay(archive):
    """Independent execution with recorded inputs rather than a live teacher."""
    from environment import WallCopyTask
    from scoring import Tolerance

    p = EpisodeParams.loads(str(archive["params"]))
    d = json.loads(str(archive["description"]))
    r = Recorder("poses" in archive)
    w = WallCopyTask(
        p,
        noise_seed=d["noise_seed"],
        motor_tail=d.get("motor_tail"),
        tol=Tolerance(**d["tol"]),
        recorder=r,
    )
    play_prefix(w, r, archive["controls"], d["extra"], len(archive["controls"]))
    out = r.data(w)
    if "lateral_contacts" in archive:
        compare_contacts(out["lateral_contacts"], archive["lateral_contacts"])
    for key in ("controls", "ticks", "q", "poses", "final_interval"):
        if key in archive:
            np.testing.assert_array_equal(out[key], archive[key], err_msg=key)
    assert w.score.end == d["end"] or w.score.end is None and d["end"] not in ("timeout", "success")
    return dict(replayed_ticks=w.score.ticks, step_count=w.i)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("file", nargs="+")
    a.add_argument("--replay", action="store_true")
    args = a.parse_args()
    for file in args.file:
        with np.load(file, allow_pickle=False) as z:
            print(file, verify(z))
            if args.replay:
                print(replay(z))
