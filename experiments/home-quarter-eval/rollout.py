"""Shared memory renderer workers and the original rollout assessment."""

import signal
import numpy as np

from episodes import initialize, record
from fast_policy import Mailbox
from home import Case


def configure_worker(q, returns, tokens, buf):
    global REQUEST, ANSWER, WORKER, SLOT
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    initialize()
    WORKER = tokens.get()
    REQUEST = q
    ANSWER = returns[WORKER]
    SLOT = Mailbox(buf, WORKER)


def infer(x):
    frame, obs, motor, tid = x
    SLOT.write(frame, obs, motor)
    REQUEST.put((WORKER, tid, infer.step))
    error = ANSWER.get(timeout=120)
    if error is not None:
        raise RuntimeError(error)
    infer.step += 5
    return SLOT.reply.copy()


infer.latest_only = True


def assessment(w, d, r):
    data = np.asarray(w.ticks)
    events = data[:, 0] > 0
    on = np.r_[False, events].astype(np.int8)
    starts = np.where(np.diff(on) == 1)[0]
    ends = np.where(np.diff(np.r_[on, 0]) == -1)[0]
    captures = [(a, b) for a, b in zip(starts, ends) if b - a >= 8]
    releases = [b for a, b in captures if b < len(events)]
    bit = np.asarray(d["bits"])
    closures = int(np.sum(np.diff(np.r_[0, bit.astype(int)]) == 1))
    r.update(
        closures=closures,
        loads=len(captures),
        losses=len(releases),
        first_try=bool(r["ok"] and closures == 1 and len(captures) == 1),
        recovered=bool(r["ok"] and (closures > 1 or len(captures) > 1)),
        time_to_completion=r["ticks"] / 240 if r["ok"] else None,
        stable_placement=bool(w.green and r["ok"]),
        loaded_rate=bool(captures),
        grasp_loss_before_release=any(not w.green or not data[b, 5] for b in releases),
    )
    if w.green:
        p = data[:, 11:14]
        g = np.array(w.detail)[:, 7:10]
        loaded = events & (p[:, 2] > 0.045)
        r["transport"] = bool(
            loaded.any()
            and np.min(np.linalg.norm(p[loaded, :2] - g[loaded, :2], axis=1)) < 0.025
        )
        r["released"] = bool(
            captures and (data[captures[0][0] :, 5:8] > 0).all(1).any()
        )
    return r


def visit(slot, case):
    infer.step = 0
    w, d, r = record(Case(**case), policy=infer)
    assert (d["times"][:, 0] == 104 + 40 * np.arange(len(d["plans"]))).all()
    assert infer.step == 5 * r["decisions"] and r["rendered_pairs"] == r["decisions"]
    assert w.score.done and w.score.ticks <= 10800
    assessment(w, d, r)
    return slot, r
