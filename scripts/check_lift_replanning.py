"""Check Lift DAgger label consistency across a five-action replan.

At each logged student query, execute five teacher actions and restart the
teacher in the resulting state. Compare its next 25 commands to the remaining
targets. Regenerate the reference with the current expert when checking an
older dataset. Use --legacy to verify the original teacher against v1 labels.
At the last query, also score full paired recovery rollouts.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np

from so101.evaluation.rollouts import make_env
from so101.expert.branches import branch_state
from so101.expert.lift import LiftExpert, LiftExpertV2, LiftExpertV4, LiftExpertV5
from so101.expert.legacy_lift import LegacyLiftExpert, LiftExpertV3


class TargetProbe(LegacyLiftExpert):
    """Diagnostic only. Preserve just the arm goal during a high, grasped restart."""

    saved_goal = None

    def _enter(self, phase):
        if phase == "lift" and self.phase == "start" and self.saved_goal is not None:
            self.high = self.saved_goal
        super()._enter(phase)
        self.saved_goal = None


def check(actual, expected, label):
    if not np.array_equal(actual, expected):
        raise ValueError(f"Replay mismatch at {label}")


def apply(env, cmd):
    info = env.step(cmd)[-1]
    check(cmd, np.asarray(info["applied_action"], dtype=np.float32), env.steps)
    return info


def decision(expert, env, prev):
    before = expert.phase
    command = expert.act(env, prev)
    # In v1, transitions after choosing the current goal apply next tick.
    return command, expert.phase if expert.version != 1 or before == "start" else before


def prefix(env, expert, seed, commands, joints=None):
    prev = env.reset(seed=seed)[0]["state"]["right_arm"]
    for cmd in commands:
        apply(env, cmd)
        prev = cmd
    if joints is not None:
        check(expert.targets.norm(env.drives["right"].read()), joints[1], (seed, env.steps, "pose"))
        check(expert.targets.norm(prev), joints[2], (seed, env.steps, "previous"))
    expert.reset(resume_motion=True)
    return prev


def query(env, expert, seed, commands, joints, labels, stride, verify_labels):
    # Only compare like-for-like chunks. Never treat a stale teacher's saved
    # continuation as the current teacher's uninterrupted plan.
    if not verify_labels:
        prev = prefix(env, expert, seed, commands, joints)
        labels = np.empty_like(labels)
        for i in range(len(labels)):
            cmd = expert.act(env, prev)
            labels[i] = expert.targets.label(cmd)
            apply(env, cmd)
            prev = cmd
    prev = prefix(env, expert, seed, commands, joints)
    initial_state = env.measure()[0]
    actual, expected = [], []
    for i, label in enumerate(labels):
        if i == stride:
            continued, next_phase = decision(expert, env, prev)
            check(expert.targets.label(continued), label, (seed, env.steps, "continuation"))
            expert = type(expert)(expert.targets)
            expert.reset(resume_motion=True)
        cmd, phase = decision(expert, env, prev)
        if i == 0:
            start = phase
        if i < stride:
            check(expert.targets.label(cmd), label, (seed, env.steps, "first chunk"))
        else:
            if i == stride:
                restarted = phase
            actual.append(cmd)
            # Decode the reference sequence with its own previous targets.
            expected.append(expert.targets.command(label, expected[-1] if expected else prev))
        apply(env, cmd)
        prev = cmd
    delta = np.abs(np.asarray(actual) - np.asarray(expected))
    fields = dict(seed=seed, step=len(commands), initial=start, continued=next_phase, restarted=restarted)
    fields["grasped"] = int(initial_state["grasped"])
    fields["clearance_mm"] = 1000 * initial_state["bottom_height_m"]
    fields["restart_from_measured_pose"] = int(expert.version == 1 and initial_state["grasped"]
                                               and initial_state["bottom_height_m"] >= .055)
    for width in (1, stride, len(delta)):
        fields[f"max_arm_deg_{width}"] = float(delta[:width, :5].max())
        fields[f"max_grip_pp_{width}"] = float(delta[:width, 5].max())
    return fields


def paired(env, expert, seed, commands, stride, joints=None, labels=None, recovery=None, kind="paired"):
    rows = []
    modes = ("continuous", "before_grasp", "after_grasp", "after_height", "repeated") if kind == "stages" else (
        "continuous", "once", "repeated")
    if kind == "retain":
        modes = ("retain",)
        expert = TargetProbe(expert.targets)
    for mode in modes:
        prev = prefix(env, expert, seed, commands, joints)
        trajectory = []
        phases = Counter()
        segments = []
        i = 0
        initial, _ = env.measure()
        ever_grasp = bool(initial["grasped"])
        reached = initial["first_crossing_tick"] is not None
        resets = retained = 0
        breaks = Counter()
        while not env.done:
            if i == stride:
                state = np.r_[branch_state(env), prev]
                if mode == modes[0]:
                    shared = state
                else:
                    check(state, shared, (seed, mode, "branch"))
            # Gate at decision boundaries. Once an event has occurred it stays
            # latched, even if the grasp is subsequently lost.
            if i and i % stride == 0 and (
                mode in ("repeated", "retain") or (mode == "once" and i == stride)
                or (mode == "before_grasp" and not ever_grasp)
                or (mode == "after_grasp" and ever_grasp)
                or (mode == "after_height" and reached)
            ):
                if (mode == "retain" and expert.phase in ("lift", "hold")
                        and env.grasp(env.contacts())[1] and env.bounds()[0][2] >= .055):
                    expert.saved_goal = expert.high.copy()
                    retained += 1
                if mode != "retain":
                    expert = type(expert)(expert.targets)
                resets += 1
                expert.reset(resume_motion=True)
            cmd, phase = decision(expert, env, prev)
            if labels is not None and i < len(labels) and not resets:
                check(expert.targets.label(cmd), labels[i], (seed, mode, i))
            if not segments or segments[-1][0] != phase:
                segments.append([phase, i])
            trajectory.append(cmd)
            phases[phase] += 1
            info = apply(env, cmd)
            ever_grasp |= bool(info["grasped"])
            reached |= info["first_crossing_tick"] is not None
            breaks.update(info.get("hold_interruptions", ()))
            prev = cmd
            i += 1
        if mode == "continuous" and recovery:
            check(info["reason"], recovery, (seed, "saved recovery"))
        if mode == modes[0]:
            reference = np.asarray(trajectory)
        identical = np.array_equal(trajectory, reference) if kind != "retain" else None
        rows.append(dict(identical=identical, seed=seed, step=len(commands), mode=mode, outcome=info["reason"],
                         finish=env.steps, grasp=int(ever_grasp),
                         height=int(info["first_crossing_tick"] is not None),
                         longest_hold_s=info["longest_hold_ticks"]/env.station.scene.physics_hz,
                         **{p: phases[p] for p in ("clear", "approach", "descend", "close", "lift", "hold")},
                         resets=resets, retained=retained, speed_breaks=breaks["speed"], drift_breaks=breaks["drift"],
                         height_breaks=breaks["height"], grasp_breaks=breaks["grasp"],
                         phase_starts=" ".join(f"{phase}@{offset}" for phase, offset in segments)))
    return rows


def init(overrides, controller, version):
    global env, expert, verify_labels
    env = make_env("lift", overrides)
    env.capture_images = False
    expert = controller()
    verify_labels = version == expert.version


def job(item):
    seed, kind, path, digest, recovery, stride = item
    if kind == "fresh":
        return paired(env, expert, seed, [], stride)
    check(hashlib.sha256(path.read_bytes()).hexdigest(), digest, path)
    with np.load(path) as z:
        steps, joints, labels, commands, phases, masks = (z[key] for key in
            ("steps", "joints", "actions", "commands", "phases", "mask"))
    indices = np.flatnonzero(phases == "student")
    k = indices[-1]
    if len(commands) != steps[k] or not masks[indices].all() or labels.shape[1] <= 2*stride:
        raise ValueError(f"Expected complete student chunks in {path}")
    if kind in ("paired", "stages", "retain"):
        return paired(env, expert, seed, commands, stride, joints[k],
                      labels[k] if verify_labels else None, recovery if verify_labels else None, kind)
    return [query(env, expert, seed, commands[:steps[i]], joints[i], labels[i], stride, verify_labels)
            for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--fresh-start", type=int, default=991000)
    parser.add_argument("--fresh-count", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--legacy", action="store_true", help="Use the archived v1 expert")
    versions.add_argument("--v2", action="store_true", help="Use the archived v2 expert")
    versions.add_argument("--v3", action="store_true", help="Use the archived v3 expert")
    versions.add_argument("--v4", action="store_true", help="Use the archived v4 expert")
    versions.add_argument("--v5", action="store_true", help="Use the archived v5 expert")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--retain", action="store_true", help="Keep the arm goal during high, grasped resets")
    probe.add_argument("--stages", action="store_true", help="Isolate pre/post-grasp reset effects only")
    args = parser.parse_args()
    if args.retain:
        if args.v2 or args.v3 or args.v4 or args.v5:
            parser.error("--retain is a diagnostic for the v1 expert")
        args.legacy = True
    if args.stride < 1 or args.fresh_count < 0 or args.workers < 1:
        parser.error("Expected positive stride, positive workers and nonnegative fresh count")
    cfg = json.loads((args.run / "run.json").read_text())
    manifest = json.loads((args.run / "dataset.json").read_text())
    demos = [r for r in manifest["episodes"] if r["source"] == "dagger"
             and (not args.seeds or r["seed"] in args.seeds)]
    if not demos or args.seeds and len(demos) != len(set(args.seeds)):
        parser.error("Check requested student seeds against the run manifest")
    if args.seeds:
        demos.sort(key=lambda r: args.seeds.index(r["seed"]))
    fresh = range(args.fresh_start, args.fresh_start + args.fresh_count)
    excluded = {r["seed"] for r in manifest["episodes"]} | set(manifest["validation_seeds"])
    if not (args.stages or args.retain) and set(fresh).intersection(excluded):
        parser.error("Fresh seeds overlap this run")
    args.output.mkdir(parents=True, exist_ok=True)
    version = manifest.get("lift_expert_version", 1)
    controller = LiftExpert
    if args.legacy:
        controller = LegacyLiftExpert
    elif args.v2:
        controller = LiftExpertV2
    elif args.v3:
        controller = LiftExpertV3
    elif args.v4:
        controller = LiftExpertV4
    elif args.v5:
        controller = LiftExpertV5
    print(f"Saved teacher v{version}, evaluating v{controller.version}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init, initargs=(cfg["arguments"]["env_override"], controller, version)) as pool:
        kinds = ("paired", "queries", "fresh")
        if args.stages or args.retain:
            kinds = ("stages" if args.stages else "retain",)
        for kind in kinds:
            tasks = ([(s, kind, None, None, None, args.stride) for s in fresh] if kind == "fresh" else
                     [(r["seed"], kind, args.run / r["file"], r["sha256"], r["recovery"], args.stride)
                      for r in demos])
            if not tasks:
                continue
            with (args.output / f"{kind}.csv").open("w", newline="") as out:
                counts = Counter()
                for i, rows in enumerate(pool.map(job, tasks)):
                    if i == 0:
                        writer = csv.DictWriter(out, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    out.flush()
                    for r in rows:
                        if kind == "queries":
                            counts["queries"] += 1
                            counts["changed_phase"] += r["continued"] != r["restarted"]
                            counts["changed_overlap"] += any(
                                value > 0 for key, value in r.items() if key.startswith(("max_arm_", "max_grip_"))
                            )
                        else:
                            counts[r["mode"]] += r["outcome"] == "success"
                            if r["identical"] is False:
                                counts["changed_trajectory"] += 1
                    if (i+1) % 20 == 0 or i+1 == len(tasks):
                        print(kind, i+1, counts, flush=True)


if __name__ == "__main__":
    main()
