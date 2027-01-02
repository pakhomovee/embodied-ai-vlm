"""Replayable physical development and qualification harness for Wall Copy."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from environment import WallCopyTask, WallEnvConfig
from evidence import Recorder, dumps, sha256, verify
from expert import VERSION
from handoffs import Prefix
from load_audit import peaks
from preflight import report as geometry_report
from query_check import verify_pairs
from telemetry import Rollout


@dataclass(frozen=True)
class Case:
    seed: int
    tier: str | None = None
    shape: tuple | None = None
    event: str = "reset"
    slot: int = 0
    overrides: dict | None = None
    suite: str = "development"
    wall: tuple | None = None

    def config(self):
        return WallEnvConfig(
            self.seed,
            self.tier,
            self.shape,
            self.wall,
            overrides=self.overrides,
            regression=self.shape is not None and len(self.shape) == 1,
        )


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    mid = (k + z * z / 2) / (n + z * z)
    rad = z * (k * (1 - k / n) + z * z / 4) ** 0.5 / (n + z * z)
    return max(0, mid - rad), min(1, mid + rad)


class Audit:
    """Watch the controller from outside, never providing input to its decisions."""

    def __init__(self):
        self.issues = {}
        self.warnings = {}
        self.prev = None
        self.last_check = 0
        self.waiting = None
        self.cold = True
        self.first = None
        self.releases = 0
        self.gates = 0
        self.maxforce = 0
        self.maxage = 0
        self.air = 0
        self.stalls = 0
        self.falls = 0
        self.escape = 0
        self.failures = 0
        self.total_delta = 0.0
        self.checked = 0
        self.last_grip = -1
        self.previous_event = None
        self.last_pair = []

    def flag(self, label, v, warning=False):
        (self.warnings if warning else self.issues).setdefault(label, v.i)

    def observe(self, v, actor, action):
        e = v.e
        if self.cold:
            self.first = dict(tick=v.i, entered=actor.phase, grip=e.grip, held=v.close)
            if (
                e.grip >= 0
                and v.close
                and not e.on[e.grip]
                and e.pos[e.grip, 2] > 25
                and not action.close
            ):
                self.flag("opened retained load at takeover", v)
            self.cold = False
        if self.prev is not None and self.prev != actor.phase:
            self.last_pair.append((self.prev, actor.phase, v.i))
            if (
                len(self.last_pair) >= 8
                and len({a for a, b, t in self.last_pair[-8:]}) == 2
                and self.last_pair[-8][2] + 125 > v.i
            ):
                self.flag("oscillation", v)
        self.prev = actor.phase
        self.maxage = max(self.maxage, actor.age)
        if actor.age == 120 and actor.phase != "finish":
            self.stalls += 1
            self.flag("long " + actor.phase, v, True)
        if actor.age > 355 and actor.phase not in ("finish", "nudge"):
            self.flag("unbounded phase", v)
        # A held cube opened well above any supporting face is a failed
        # delivery. A later rescue does not excuse an arbitrary drop.
        if e.grip >= 0:
            idx = e.grip
            pt = e.pos[idx]
            if not e.on[idx] and pt[2] > 22:
                self.air |= 1 << idx
            if v.close and not action.close and self.air & (1 << idx):
                if actor.phase == "release":
                    self.releases += 1
                    if actor.goal is not None:
                        excess = pt[2] - actor.goal[2] - 14.5 * (sum(abs(e.rot[idx, 2])) - 1.0)
                        if excess > 5 or norm2(pt[:2] - actor.goal[:2]) > 11:
                            self.flag("unsupported opening", v)
                    self.waiting = idx
                elif actor.phase != "putaside":
                    self.flag("opening on viable load", v)
                self.air &= ~(1 << idx)
        elif self.last_grip >= 0 and v.close and self.air & (1 << self.last_grip):
            self.falls += 1
        self.last_grip = e.grip
        if len(actor.audit) > self.last_check:
            self.last_check = len(actor.audit)
            self.checked += 1
            self.waiting = None
        if self.waiting is not None and actor.phase in (
            "launch",
            "descend",
            "approach",
            "transit",
            "close",
        ):
            self.flag("skipped placement check", v)
        if actor.phase == "nudge" and actor.nudge and actor.nudge.state == "advance":
            if e.grip >= 0:
                self.flag("opposed grasp during nudge", v)
        peak = 240 * float(v.pad_peak.max())
        self.maxforce = max(self.maxforce, peak)
        if peak > 250:
            self.flag("jaw load guard", v)
        if not np.isfinite(e.pos).all() or not np.isfinite(v.q).all():
            self.flag("nonfinite", v)
        if self.waiting is None and actor.phase == "finish" and actor.age > 100 and actor.age % 60 == 0:
            self.flag("long final dwell", v, True)


def norm2(arr):
    return float(np.sqrt(arr @ arr))


def inspect_fields(status):
    return dict(
        count=status.count,
        ids=status.ids,
        issue=status.issues,
        grid=status.grid,
        layer=status.pair,
        gap=status.gap,
        row=status.row,
        tilt=status.tilt,
        yaw=status.yaw,
        margin=status.margin,
        extra=status.extra,
    )


def evaluate(case, folder, idx, save="all", mode="deferred", control_limit=None, verify_trace=True):
    start = time.monotonic()
    rec = Recorder(poses=save == "poses")
    row = dict(idx=idx, case=asdict(case), version=VERSION)
    w = WallCopyTask(case.config(), mode=mode, recorder=rec, read_back=True)
    first = geometry_report(w.state())
    row.update(
        inventory=w.inventory,
        route=w.route,
        geometry=first,
        variant=w.variant,
        invalid_draws=dict(Counter(w.rejected)),
        shape=tuple(map(len, w.p.wall)),
        params_sha=__import__("hashlib").sha256(w.p.dumps().encode()).hexdigest(),
    )
    f = Prefix(case.event, case.slot)
    a = f.actor() if f.handoff is None else Rollout(verify_calls=True)
    teacher_history = []
    audit = Audit()
    while not w.done:
        if control_limit and w.i >= control_limit:
            w.stop = "development limit"
            break
        v = w.state()
        if tuple(map(tuple, v.pending())) != tuple(map(tuple, w.motor.queue)):
            raise AssertionError("queue reconstruction")
        u = a.act(f.view(v))
        if a.stop:
            w.stop = a.stop
            break
        if f.handoff is None:
            u, swap = f.control(w, a, v, u)
            if f.rejected:
                w.stop = "trigger incomplete"
                break
            if swap:
                teacher_history = a.events
                before = (
                    (a.phase, a.i, a.cell, u.arm.tobytes(), bool(u.close))
                    if isinstance(a, Rollout)
                    else None
                )
                a = Rollout(verify_calls=True)
                u = a.act(v)
                if before is not None:
                    if before != (a.phase, a.i, a.cell, u.arm.tobytes(), bool(u.close)):
                        raise AssertionError(f"restart changed a command at {v.i}")
                    f.evidence["same_decision"] = True
                if a.stop:
                    w.stop = a.stop
                    break
        if f.handoff is not None:
            audit.observe(v, a, u)
        rec.phase = a.phase
        rec.body = a.i
        rec.cell = a.cell
        if "jaw load guard" in audit.issues or "nonfinite" in audit.issues:
            w.stop = "safety stop"
            break
        if f.handoff is not None:
            a.mark_issued(v.i, u)
        w.step(u, expert=True)
    f.unlock(w.i)
    s = w.score
    end = s.end or w.stop or "unknown"
    triggered = f.handoff is not None and not f.rejected
    # The last action can end the episode or stop the actor before the
    # next call to Audit.observe. Include partial final intervals too.
    forces = peaks(rec.t[: s.ticks], f.handoff)
    if forces["peak_force"] > 250.0:
        audit.issues.setdefault("jaw load guard", (forces["peak_tick"] - 1) // 8)
    if audit.waiting is not None and end == "success":
        audit.issues["unverified final release"] = w.i
    passed = end == "success" and not audit.issues and triggered
    status = (
        "pass" if passed else "incomplete" if not triggered or end == "development limit" else "fail"
    )
    result = s.g.inspect(w.e, s.grasped)
    checks = [dict(t=t, i=i, k=k, **inspect_fields(c)) for t, i, k, c in a.audit]
    d = w.p.dynamics
    row.update(
        end=end,
        physical_success=end == "success",
        status=status,
        passed=passed,
        triggered=triggered,
        handoff=f.handoff,
        proof=f.evidence,
        missed_reason=f.rejected,
        issues=audit.issues,
        warnings=audit.warnings,
        entry=audit.first,
        peak_observed_before_command=audit.maxforce,
        **forces,
        checks=checks,
        checked=audit.checked,
        deliveries=audit.releases,
        dropped=audit.falls,
        stalls=audit.stalls,
        longest_phase=audit.maxage,
        clips=w.motor.nclip,
        motor=dict(
            mu=[d.wood, d.jaw, d.table],
            bias=d.bias,
            delay=d.delay,
            servo_delay=d.servo_ticks,
            sigma=d.sigma,
            rho=d.rho,
        ),
        controls=w.i,
        ticks=s.ticks,
        budget=w.p.horizon,
        dwell=s.best,
        ref_shift=s.ref_max,
        grasped=s.grasped.bit_count(),
        failures=a.failures,
        phase=a.phase,
        prefix=teacher_history,
        events=a.events,
        pushes=a.pushes,
        abstentions=a.abstentions,
        safeguards=a.safeguards,
        landing_updates=a.placement_updates,
        spacing_repairs=a.spacing_repairs,
        top_rechecks=a.top_rechecks,
        level_attempts=a.level_attempts,
        final_adjustments=a.settling_attempts,
        slides=a.slides,
        contact_repairs=a.seat_proofs,
        final=inspect_fields(result),
        shift=f.pulses,
        locks=f.lock_log,
        reset_count=len(s.resets),
    )
    if triggered:
        row["queries"] = a.query_summary()
        verify_pairs(row, rec.c[: w.i])
        if row["queries"]["calls"] != row["queries"]["fresh_comparisons"]:
            raise AssertionError("unpaired expert call")
    metadata = dict(
        idx=idx,
        case=asdict(case),
        version=VERSION,
        pulses=f.pulses,
        locks=f.lock_log,
        handoff=f.handoff,
        slides=a.slides,
        contact_repairs=a.seat_proofs,
    )
    if verify_trace and w.i:
        row["audit"] = verify(rec.data(w, metadata))
    if save in ("all", "poses") or save == "fail" and not passed:
        path = Path(folder) / f"{idx:06d}.npz"
        row["sha256"] = rec.save(path, w, metadata)
        row["trace"] = path.name
    row["runtime"] = time.monotonic() - start
    return row


def safe_run(item):
    case, folder, idx, save, mode, limit, check = item
    try:
        row = evaluate(case, folder, idx, save, mode, limit, check)
        if case.suite == "nudge-replay":
            from audit_contact import require_correction

            require_correction(folder, row)
        return json.loads(dumps(row))
    except Exception:
        return dict(
            idx=idx,
            case=asdict(case),
            version=VERSION,
            status="invalid",
            passed=False,
            end="harness",
            error=traceback.format_exc(),
        )


def manifest(folder, cases):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    src = folder / "src"
    src.mkdir()
    for f in (
        *Path(".").glob("*.py"),
        Path("run"),
        Path("plant_fir.npz"),
        Path("simulator.sha256"),
        Path("spec.md") if Path("spec.md").is_file() else Path("../../spec.md"),
        Path("README.md"),
        Path("QUALIFICATION.md"),
        Path("METRICS.md"),
    ):
        if f.is_file():
            shutil.copyfile(f, src / f.name)
    (src / "revision.txt").write_text(VERSION.removeprefix("wall-") + "\n")
    hashes = {f.name: sha256(f) for f in src.iterdir()}
    caselist = folder / "cases.jsonl"
    caselist.write_text("".join(dumps(asdict(c)) + "\n" for c in cases))
    info = dict(
        version=VERSION,
        cases=len(cases),
        manifest=sha256(caselist),
        source=hashes,
        simulator="8308d80e903afd0bba0706a15628c08888dc04ce",
        python=sys.version,
        created=time.time(),
        argv=sys.argv,
    )
    (folder / "run.json").write_text(dumps(info) + "\n")


def panel(folder, cases, workers=6, save="all", mode="deferred", limit=None, check=True):
    t = time.monotonic()
    folder = Path(folder)
    manifest(folder, cases)
    results = []
    with (folder / "results.jsonl").open("x") as out, ProcPool(workers) as pool:
        tasks = [
            pool.submit(safe_run, (case, folder, i, save, mode, limit, check))
            for i, case in enumerate(cases)
        ]
        for f in as_completed(tasks):
            r = f.result()
            results.append(r)
            out.write(dumps(r) + "\n")
            out.flush()
            if len(results) % 5 == 0 or len(results) == len(cases):
                print(
                    f"{len(results)}/{len(cases)} in {time.monotonic() - t:.1f}s",
                    dict(Counter(x["status"] for x in results)),
                )
            if "error" in r and sum("error" in v for v in results) <= 2:
                print(r["error"])
    summary = dict(
        scheduled=len(cases),
        finished=len(results),
        counts=Counter(x["status"] for x in results),
        time_s=time.monotonic() - t,
    )
    (folder / "counts.json").write_text(dumps(summary) + "\n")
    return results


def ProcPool(workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", type=int, default=7000)
    ap.add_argument("-n", type=int, default=4)
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--tiers", default="mixed")
    ap.add_argument("--events", default="reset")
    ap.add_argument("--shape")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--save", choices=("all", "poses", "fail", "none"), default="all")
    ap.add_argument("--native", action="store_true")
    args = ap.parse_args()
    cases = [
        Case(
            i,
            None if t == "mixed" else t,
            tuple(map(int, args.shape)) if args.shape else None,
            h,
            i % 3,
        )
        for i in range(args.base, args.base + args.n)
        for t in args.tiers.split(",")
        for h in args.events.split(",")
    ]
    panel(
        Path(os.environ["WALL_RUN"]) / "panel" / args.name,
        cases,
        args.j,
        args.save,
        "native" if args.native else "deferred",
        args.limit,
    )
