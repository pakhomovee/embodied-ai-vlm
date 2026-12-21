"""SAPIEN-only action chunk experiment for a recorded MT-01 home Lift run."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from scripts.mt01_action_chunks import LiftChunks, history_steps
from scripts.mt01_grasp_alignment import initial_center
from scripts.mt01_grasp_study import read_session, replay


class ChunkExecution(LiftChunks):
    """Consume more of a frozen 30-action prediction in simulation.

    Normally keep the trained history at [-15, -10, -5, 0] commands relative to
    each new plan. In the alternate test use the last four planning instants.
    No changes to the source policy, its stride, the decoder or controller.
    """

    def __init__(self, length, *, replan_history=False):
        if not 5 <= length <= 30:
            raise ValueError("Choose 5 through 30 commands per plan")
        self.length = length
        self.replan_history = replan_history

    def prepare(self, source, session):
        if session.command_ages is None or len(session.command_ages) < len(session.times):
            raise ValueError("Need camera ages at every observation")
        super().__init__(source, self.length, spacing=self.length if self.replan_history else source.stride)
        self.samples = {
            index for start in range(0, len(session.times), self.length)
            for index in history_steps(start, self.spacing)
        }
        return self.samples

    def needs_frame(self):
        return self.step in self.samples


def rephase(times, stride, length, plan_ms=None):
    """Move measured planning costs to new plan boundaries, preserving post-send waits."""
    if length == stride and plan_ms is None:
        return times.copy()
    costs = times[:, 1] - times[:, 0]
    waits = times[1:, 0] - times[:-1, 1]
    ordinary = np.flatnonzero(np.arange(len(times)) % stride)
    elapsed = costs.copy()
    elapsed[stride::stride] = np.median(costs[ordinary])
    if plan_ms is None:
        elapsed[length::length] = np.resize(costs[stride::stride], len(elapsed[length::length]))
    else:
        elapsed[length::length] = plan_ms / 1000
    sent = np.r_[0., np.cumsum(waits + elapsed[1:])]
    return np.column_stack((sent - elapsed, sent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[5, 6, 7, 8, 9, 10, 12, 15, 20, 30])
    parser.add_argument("--xy", action="append", nargs=2, type=float, metavar=("X_MM", "Y_MM"))
    parser.add_argument("--age-ms", type=float, nargs="+", default=[0.])
    parser.add_argument("--commands", type=int)
    parser.add_argument("--rephase", action="store_true", help="Move logged inference delays to each new plan")
    parser.add_argument("--plan-ms", type=float, help="Override warm inference cost with --rephase")
    parser.add_argument("--replan-history", action="store_true", help="Use four replans instead of five-step spacing")
    parser.add_argument("--output", type=Path, help="Write clean JSON lines separately from renderer output")
    args = parser.parse_args()
    if args.plan_ms is not None and (not args.rephase or not np.isfinite(args.plan_ms) or args.plan_ms <= 0):
        parser.error("--plan-ms requires --rephase and a positive finite duration")
    s = read_session(args.log)
    if s.wrist_plane_mm is None or s.command_ages is None:
        parser.error("Use a corrected home session with camera ages")
    if any(not 5 <= x <= 30 for x in args.lengths) or any(not np.isfinite(x) or x < 0 for x in args.age_ms):
        parser.error("Use lengths 5 to 30 and finite nonnegative extra camera delays")
    n = len(s.times) if args.commands is None else args.commands
    if not 26 <= n <= len(s.times):
        parser.error("Choose at least 26 commands and no more than the recorded run")
    if args.xy is None:
        xy = initial_center(s)
        if xy is None:
            parser.error("Provide a cube center in mm with --xy")
        args.xy = [xy.round(1).tolist()]
    if args.output:
        args.output = args.output.resolve()
        args.output.touch(exist_ok=False)
    for xy in args.xy:
        for age in args.age_ms:
            for length in args.lengths:
                execution = ChunkExecution(length, replan_history=args.replan_history)
                times = s.times[:n]
                if args.rephase:
                    times = rephase(times, s.stride, length, args.plan_ms)
                sample = replace(s, times=times, angles=s.angles[:n])
                result = replay(sample, xy, "recorded", True, age, s.wrist_plane_mm, execution=execution)
                result.update(length=length, clock="rephased" if args.rephase else "recorded",
                              history_spacing=execution.spacing, plans=execution.plans,
                              actions=execution.step, budget=n, close_count=execution.close_count,
                              plan_ms=args.plan_ms,
                              min_open_after_25_pct=round(execution.min_open_after_25, 2)
                              if execution.step > 25 else None)
                line = json.dumps(result, allow_nan=False)
                if args.output:
                    with args.output.open("a") as out:
                        print(line, file=out)
                print(line, flush=True)


if __name__ == "__main__":
    main()
