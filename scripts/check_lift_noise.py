"""Score Lift under independent Gaussian errors on the expert's final arm commands.

The controller never sees the random draws. Only the original joint and slew
limits operate between adding the noise and stepping the simulator.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.evaluation.rollouts import make_env
from so101.expert.legacy_lift import LiftExpertV3
from so101.expert.lift import LiftExpert, LiftExpertV2, LiftExpertV4, LiftExpertV5

PHASES = ("clear", "approach", "descend", "close", "lift", "hold")
CONTROLLERS = {cls.version: cls for cls in (LiftExpertV2, LiftExpertV3, LiftExpertV4, LiftExpertV5, LiftExpert)}


class InsetLiftExpert(LiftExpert):
    """Control experiment with 3 degrees of extra travel on both endpoint axes."""

    def _carry_goal(self):
        return super()._carry_goal() + np.array([0., 3., 0., -3., 0.])


def rollout(env, seed, sigma, noise_offset=1000000, version=LiftExpert.version, limits=None, *,
            inset=False, stop_at_hold=False, observe=None):
    prev = env.reset(seed=seed)[0]["state"]["right_arm"]
    limits = limits or JointTargets(**compose_run("training").targets)
    controller = InsetLiftExpert if inset else CONTROLLERS[version]
    expert = controller(JointTargets(limits.lower.copy(), limits.upper.copy(), limits.slew.copy(), limits.epsilon))
    shocks = np.random.default_rng(seed + noise_offset).standard_normal((env.config.max_steps, 5))
    trace, rollbacks, errors = [], [], []
    first_hold = None
    last, lost, below = -1, False, False
    while not env.done:
        nominal = expert.act(env, prev)
        noisy = nominal.copy()
        phase = expert.phase
        if phase == "hold" and first_hold is None:
            first_hold = env.steps + 1
        # Latch off before the first hold action, even if the arm later retries.
        injecting = not stop_at_hold or first_hold is None
        if injecting:
            noisy[:5] += sigma * shocks[env.steps]
        action = limits.demonstration(noisy, prev)
        info = env.step(action)[-1]
        prev = np.asarray(info["applied_action"], dtype=np.float32)
        if not np.array_equal(action, prev) or prev[5] != nominal[5]:
            raise RuntimeError(f"Unexpected command change at {seed}, step {env.steps}")
        errors.append(prev[:5] - nominal[:5])
        if observe is not None:
            observe(env, phase, injecting, info, nominal, prev)
        index = PHASES.index(phase)
        if index != last:
            trace.append([env.steps, phase])
            if index < last:
                rollbacks.append([env.steps, PHASES[last], phase])
        last = index
        if phase in ("lift", "hold") and not info["grasped"]:
            lost = True
        if phase == "hold" and info["bottom_height_m"] < env.config.height_m:
            below = True
    phases = tuple(p for _, p in trace)
    return dict(seed=seed, version=version, sigma_deg=sigma, steps=env.steps, reason=info["reason"],
                first_hold_step=first_hold, noisy_steps=first_hold - 1 if stop_at_hold and first_hold else env.steps,
                trace=trace, rollbacks=rollbacks, lost_grasp=lost, below_height_in_hold=below,
                hold_ticks=info["longest_hold_ticks"], commanded_rmse_deg=float(np.sqrt(np.mean(np.square(errors)))),
                reached_hold_in_order=phases[:len(PHASES)] == PHASES,
                clean_success=info["reason"] == "success" and phases == PHASES and not lost and not below)


def batch(args, seeds):
    env = make_env("lift")
    env.capture_images = False
    limits = JointTargets(**compose_run("training").targets)
    try:
        if env.config.control_hz != 30 or env.config.max_steps != 45 * env.config.control_hz or env.required_ticks != 720:
            raise ValueError("Expected Lift with 30 Hz control, 1,350 actions and a three-second hold")
        return [rollout(env, seed, sigma, args.noise_offset, version, limits, inset=args.inset,
                        stop_at_hold=args.stop_at_hold)
                for seed in seeds for sigma in args.sigma for version in args.version]
    finally:
        env.close()


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["version"], row["sigma_deg"]), []).append(row)
    for (version, sigma), group in sorted(groups.items()):
        yield dict(version=version, sigma_deg=sigma, total=len(group),
                   reached_hold=sum(r["first_hold_step"] is not None for r in group),
                   reached_hold_in_order=sum(r["reached_hold_in_order"] for r in group),
                   no_rollback=sum(not r["rollbacks"] for r in group),
                   success=sum(r["reason"] == "success" for r in group),
                   clean_success=sum(r["clean_success"] for r in group),
                   median_longest_hold_s=median(r["hold_ticks"] for r in group) / 240,
                   mean_command_rmse_deg=mean(r["commanded_rmse_deg"] for r in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=float, nargs="+", default=[0, .25, .4, .5, 1., 10.])
    parser.add_argument("--version", type=int, nargs="+", choices=sorted(CONTROLLERS), default=[LiftExpert.version])
    parser.add_argument("--inset", action="store_true", help="Move the current carry pose 3 degrees inside the limits")
    parser.add_argument("--stop-at-hold", action="store_true",
                        help="Switch off noise permanently starting with the first hold command")
    parser.add_argument("--seed-start", type=int, default=810000)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--noise-offset", type=int, default=1000000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.inset and args.version != [LiftExpert.version]:
        parser.error("--inset only applies to the current Lift expert")
    if (not np.isfinite(args.sigma).all() or min(*args.sigma, args.seed_start, args.noise_offset) < 0
            or min(args.episodes, args.workers) < 1):
        parser.error("Expected nonnegative sigma and seeds, positive episodes and workers")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    count = min(args.workers, len(seeds))
    with ProcessPoolExecutor(count, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(batch, args, seeds[i::count]) for i in range(count)]
        rows = sorted((r for job in jobs for r in job.result()), key=lambda r: (r["version"], r["sigma_deg"], r["seed"]))
    summary = list(summarize(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(noise_offset=args.noise_offset, inset=args.inset, stop_at_hold=args.stop_at_hold,
                  summary=summary, episodes=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
