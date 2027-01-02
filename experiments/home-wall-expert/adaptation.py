"""Paired development checks for dependence on episode context.

The comparison controller can be given nominal estimates of one parameter
group. No change is made to the actual command adapter or physical plant.
All arms receive the same action cap, gain/offset conversion and grasp rule.
"""

import argparse
import multiprocessing as mp
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from assessment import Audit
from environment import InvalidReset, WallCopyTask
from evidence import Recorder, dumps, verify
from expert import VERSION
from handoffs import Prefix
from load_audit import peaks
from params import BIAS, NoStart, WallEnvConfig
from query_check import verify_pairs
from telemetry import Rollout


def estimated(v, mask):
    if mask == "informed":
        return v
    d = v.params.dynamics
    changes = {}
    if mask in ("blind", "bias"):
        changes.update(bias=(0.0,) * 5)
    if mask in ("blind", "latency"):
        changes.update(delay=0, servo_ticks=4)
    if mask in ("blind", "base"):
        changes.update(base_delta=(0.0,) * 3)
    if mask in ("blind", "materials"):
        changes.update(wood=1.0, table=1.0, jaw=1.0, density=550.0)
    if mask in ("blind", "drive"):
        changes.update(k=(1.0,) * 6, damping=(1.0,) * 6)
    if not changes:
        raise ValueError("unknown comparison")
    context = replace(v.params, dynamics=replace(d, **changes))
    if mask in ("blind", "materials"):
        return replace(v, params=context, mass=v.mass * (550.0 / d.density))
    return replace(v, params=context)


def vary(tier, key, polarity):
    side = polarity
    values = dict(
        wood=dict(wood=1.0 + 0.30 * side),
        jaw=dict(jaw=1.0 + 0.30 * side),
        table=dict(table=1.0 + 0.30 * side),
        density=dict(density=550.0 + 165.0 * side),
        latency=dict(delay=0 if side < 0 else 4),
        transfer=dict(servo_ticks=4 + 2 * side),
        base=dict(base_delta=(9.0 * side, 9.0 * side, 4.5 * side)),
        drive=dict(k=(1.0 + 0.20 * side,) * 6),
        damping=dict(damping=(1.0 + 0.20 * side,) * 6),
        bias=dict(bias=(BIAS if tier == "strong" else np.array([5.0] * 5)) * side),
        brightness={},
        random={},
    )
    return values[key]


def common_base_scene(seed, tier, shape):
    """Do not let a new base pose also move stock, the wall or the start.

    Establish feasibility for both bases before executing either trial.
    Rejected physical starts are recorded. A planner failure is not a
    reason to substitute another scene.
    """
    cfg = WallEnvConfig(seed, tier, shape)
    rejected = Counter()
    for variant in range(400):
        try:
            p = cfg.sample(variant)
            for polarity in (-1, 1):
                change = vary(tier, "base", polarity)
                candidate = replace(p, dynamics=replace(p.dynamics, **change))
                w = WallCopyTask(candidate, noise_seed=seed)
                del w
            return p, dict(rejected)
        except (InvalidReset, NoStart) as err:
            rejected[str(err)] += 1
    raise ValueError("no jointly feasible physical start")


def trial(seed, tier, variable, sign, mask, shape, folder, label, common=None, event="reset"):
    requested = vary(tier, variable, sign)
    rec = Recorder(poses=True)
    if common is None:
        w = WallCopyTask(
            WallEnvConfig(seed, tier, shape, overrides=requested), recorder=rec, read_back=True
        )
    else:
        fixed = replace(common, dynamics=replace(common.dynamics, **requested))
        w = WallCopyTask(fixed, noise_seed=seed, recorder=rec, read_back=True)
    if variable == "brightness":
        p = replace(w.p, appearance=replace(w.p.appearance, brightness=0.8 if sign < 0 else 1.1))
        rec = Recorder(poses=True)
        w = WallCopyTask(p, noise_seed=seed, recorder=rec, read_back=True)
    start = w.p.dumps()
    t0 = time.perf_counter()
    f = Prefix(event, seed % 3)
    a = f.actor() if f.handoff is None else Rollout(verify_calls=True)
    audit = Audit()
    while not w.done:
        v = w.state()
        if f.handoff is None:
            action = a.act(f.view(v))
            if a.stop:
                w.stop = a.stop
                break
            action, swap = f.control(w, a, v, action)
            if f.rejected:
                w.stop = "trigger incomplete"
                break
            if swap:
                a = Rollout(verify_calls=True)
                action = a.act(estimated(v, mask))
        else:
            action = a.act(estimated(v, mask))
        if a.stop:
            w.stop = a.stop
            break
        if f.handoff is not None:
            audit.observe(v, a, action)
        rec.phase = a.phase
        rec.body = a.i
        rec.cell = a.cell
        if f.handoff is not None:
            a.mark_issued(v.i, action)
        w.step(action, expert=True)
    f.unlock(w.i)
    meta = dict(
        comparison=mask,
        variable=variable,
        requested=requested,
        version=VERSION,
        event=event,
        handoff=f.handoff,
        pulses=f.pulses,
        locks=f.lock_log,
    )
    check = verify(rec.data(w, meta))
    path = folder / (label + ".npz")
    digest = rec.save(path, w, meta)
    ctrl = rec.c[: w.i]
    pre = next((int(e[0]) for e in a.events if e[2] == "secure"), None)
    first_issue = next(((step, i, k, s.issues[k]) for step, i, k, s in a.audit if not s.valid[k]), None)
    measured = peaks(rec.t[: w.score.ticks], f.handoff)
    if measured["peak_force"] > 250.0:
        audit.issues.setdefault("jaw load guard", (measured["peak_tick"] - 1) // 8)
    if audit.waiting is not None and w.score.end == "success":
        audit.issues.setdefault("unconfirmed placement", w.i)
    success = w.score.end == "success" and not audit.issues and f.handoff is not None and not f.rejected
    info = dict(
        seed=seed,
        event=event,
        handoff=f.handoff,
        triggered=f.handoff is not None and not f.rejected,
        missing=f.rejected,
        evidence=f.evidence,
        free_pad=a.pushes,
        held_slides=a.slides,
        end_grid_mm=max(w.score.g.inspect(w.e, w.score.grasped).grid),
        tier=tier,
        mask=mask,
        variable=variable,
        sign=sign,
        version=VERSION,
        params_hash=sha256(start.encode()).hexdigest(),
        trace=path.name,
        sha256=digest,
        first_capture=pre,
        first_issue=first_issue,
        passed=success,
        issues=audit.issues,
        reason=w.score.end or w.stop,
        checks=len(a.audit),
        retries=a.failures,
        corrections=len(a.pushes) + len(a.slides),
        sim_s=w.score.ticks / 240,
        audit=check,
        runtime=time.perf_counter() - t0,
    )
    if info["triggered"]:
        info["queries"] = a.query_summary()
        verify_pairs(info, ctrl)
    return info, ctrl


def group(job):
    number, folder, seed, tier, variable, masks, shape, event = job
    reference = None
    common, rejected = common_base_scene(seed, tier, shape) if variable == "base" else (None, {})
    out = []
    for side in (0,) if variable == "random" else (-1, 1):
        same_plant = None
        for mode in masks:
            label = f"{number:05d}-{side:+d}-{mode}"
            info, cmd = trial(seed, tier, variable, side, mode, shape, folder, label, common, event)
            if same_plant is None:
                same_plant = info, cmd
            else:
                original, prefix = same_plant
                if (
                    original["params_hash"] != info["params_hash"]
                    or original["handoff"] != info["handoff"]
                ):
                    raise ValueError("unpaired context trial")
                n = info["handoff"]
                np.testing.assert_array_equal(prefix[:n], cmd[:n])
            info["common_rejections"] = rejected
            if reference is None:
                reference = cmd
            count = min(len(reference), len(cmd))
            different = np.flatnonzero(
                (abs(reference["reported"][:count] - cmd["reported"][:count]) > 1e-7).any(1)
                | (reference["close"][:count] != cmd["close"][:count])
            )
            info["first_difference"] = int(different[0]) if len(different) else None
            if variable == "brightness" and mode == "informed" and masks[0] == "informed":
                np.testing.assert_array_equal(cmd, reference)
            out.append(info)
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--base", type=int, default=74000)
    cli.add_argument("-n", type=int, default=2)
    cli.add_argument("-j", type=int, default=5)
    cli.add_argument("--tiers", default="moderate,strong")
    cli.add_argument("--vary", default="random")
    cli.add_argument("--models", default="informed,blind")
    cli.add_argument("--shape", default="21")
    cli.add_argument("--events", default="reset")
    args = cli.parse_args()
    folder = Path(os.environ["WALL_RUN"]) / "sensitivity" / args.name
    (folder / "src").mkdir(parents=True)
    for path in [*Path(".").glob("*.py"), Path("run"), Path("plant_fir.npz")]:
        shutil.copyfile(path, folder / "src" / path.name)
    jobs = []
    for seed in range(args.base, args.base + args.n):
        for t in args.tiers.split(","):
            for key in args.vary.split(","):
                for event in args.events.split(","):
                    jobs.append(
                        (
                            len(jobs),
                            folder,
                            seed,
                            t,
                            key,
                            args.models.split(","),
                            tuple(map(int, args.shape)),
                            event,
                        )
                    )
    (folder / "plan.json").write_text(dumps(jobs))
    with (
        (folder / "results.jsonl").open("x") as log,
        ProcessPoolExecutor(max_workers=args.j, mp_context=mp.get_context("spawn")) as pool,
    ):
        for n, task in enumerate(as_completed([pool.submit(group, j) for j in jobs])):
            for result in task.result():
                log.write(dumps(result) + "\n")
            log.flush()
            if n % 5 == 4 or n == len(jobs) - 1:
                print(n + 1, "of", len(jobs))


if __name__ == "__main__":
    main()
