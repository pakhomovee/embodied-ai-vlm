"""Offline Round 30 home Lift tests with independent, physics-only scoring."""
import argparse
import json
import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.mt06_grasp_lift import GraspAndLift, GraspStop, HoldComplete
from scripts.mt06_lift_study import initial_center, mt06, sim, study, trial

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "runs/console-v2"
RECENT = ("7agb_99m", "i62x6pld", "ykn0cwnh", "23eikdnn")


class Score(sim.LiftEnv):
    """Keep stepping beyond 50 mm. Track the release's 3 mm / 3 degree stable window."""

    def __init__(self):
        super().__init__()
        self.windows = np.empty((0, 8))
        self.peak = self.longest = 0.
        self.contact = self.grasped = False

    def measure_tick(self):
        m, why = super().measure_tick()
        self.peak = max(self.peak, m["bottom_height_m"] * 1000)
        self.grasped |= bool(m["grasped"])
        if not self.contact:
            for c in self.world.scene.get_contacts():
                if self.table_body in c.bodies and any(b in self.jaws for b in c.bodies):
                    if any(pt.separation <= 1e-5 or self.loaded(pt) for pt in c.points):
                        self.contact = True
        if m["grasped"] and m["bottom_height_m"] >= .05:
            pose = self.cubes["red"].pose
            q = pose.q.astype(float)
            q /= np.linalg.norm(q)
            drift = np.linalg.norm(self.windows[:, 1:4] - pose.p, axis=1)
            alignment = np.abs(np.einsum("ij,j->i", self.windows[:, 4:], q))
            valid = (drift <= .00300001) & (alignment >= np.cos(np.deg2rad(1.5)) - 1e-9)
            self.windows = np.vstack([self.windows[valid], np.r_[self.physics_ticks, pose.p, q]])
            self.longest = max(self.longest, (self.physics_ticks - self.windows[0, 0]) / self.station.scene.physics_hz)
        else:
            self.windows = self.windows[:0]
        return m, "fall" if why == "fall" else None


class LaggedScore(Score):
    """Sensitivity to the previously fitted 3 and 7 tick shoulder and elbow delays."""

    def step(self, action, *, observe_tick=None):
        if not hasattr(self, "pending"):
            self.pending = {}
            self.current = self.drives["right"].read().copy()
            self.last = None
            self.config.max_steps *= 4
        if not np.array_equal(action, self.last):
            for joint, delay in enumerate((0, 3, 7, 0, 0, 0)):
                self.pending.setdefault(self.physics_ticks + delay, {})[joint] = action[joint]
            self.last = action.copy()
        remaining = self.substeps
        while remaining:
            for j, value in self.pending.pop(self.physics_ticks, {}).items():
                self.current[j] = value
            next_tick = min(self.pending, default=self.physics_ticks + remaining)
            self.substeps = min(remaining, next_tick - self.physics_ticks)
            info = super().step(self.current.copy(), observe_tick=observe_tick)
            if self.done:
                break
            remaining -= self.substeps
        return info


def simulate(session, xy, *, mode="assist", split=False, seed=9_000_000, recorded=False, lag=False,
             suppress_close=False):
    score = LaggedScore() if lag else Score()
    phases = []
    policy = mt06.DummyPolicy(mt06.DummyPolicyConfig(), episode_seed=seed)
    if recorded:
        # Replay sent arm goals plus original CLOSE logits. Jaw feedback, camera
        # checks and the assisted motion after handoff still run in simulation.
        def replay_plan(task, q, frames):
            i = policy.step
            indices = np.minimum(np.arange(i, i + policy.stride), len(session.times) - 1)
            chunk = session.targets[indices] + session.offset
            chunk[:, 5] = session.logits[i // policy.stride]
            return chunk

        policy._plan = replay_plan
    if suppress_close:
        # Keep the arm predictions and decoder. Exercise only the wrist trigger.
        original_plan = policy._plan

        def open_plan(task, q, frames):
            chunk = original_plan(task, q, frames).copy()
            chunk[:, 5] = -1.
            return chunk

        policy._plan = open_plan
    if mode == "assist":
        policy.grasp_lift = GraspAndLift(
            clock=lambda: score.physics_ticks / score.station.scene.physics_hz,
            report=lambda **kw: phases.append(kw),
        )
    elif mode == "finish":
        policy.finish_close = True
    elif mode != "baseline":
        raise ValueError("Unknown mode")
    outcome = "budget"
    with (patch.object(sim, "LiftEnv", return_value=score),
          patch.object(sim.home, "_add_follower", partial(sim.home._add_follower, split_fixed_jaw=split))):
        try:
            result = trial(session, session.angles[0] + session.offset, xy, "mt06", seed, policy=policy)
            outcome = result["outcome"]
        except HoldComplete:
            outcome = "complete"
        except GraspStop as error:
            outcome = str(error)
    return dict(mode=mode, revision=mt06.REVISION, seed=None if recorded else seed, split=split, recorded=recorded,
                lag=lag, suppress_close=suppress_close, xy_mm=xy, outcome=outcome, phases=phases,
                grasped=score.grasped, peak_mm=round(score.peak, 2), hold_s=round(score.longest, 4),
                table_contact=score.contact, stable=bool(score.longest >= 3.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", default=RECENT[:2])
    parser.add_argument("--modes", nargs="+", choices=("assist", "finish", "baseline"), default=["assist"])
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--recorded", action="store_true", help="Substitute logged arm targets and CLOSE logits")
    parser.add_argument("--suppress-close", action="store_true", help="Test wrist closure with policy CLOSE disabled")
    parser.add_argument("--lag", action="store_true", help="Add estimated shoulder and elbow delays")
    parser.add_argument("--seed", type=int, default=9_000_000)
    args = parser.parse_args()
    if mt06.ROUND != "30":
        parser.error("Set MT06_ROUND=30 or use the Round 30 launcher.")
    folder = Path(tempfile.mkdtemp(dir=ROOT / "runs/mt06", prefix="grasp-lift-"))
    print("SAPIEN simulation only · MT-06 round 30 · no hardware", flush=True)
    print(f"Offline results in {folder}", flush=True)
    with (folder / "results.jsonl").open("x") as stream:
        for tag in args.logs:
            s = study.read_session(LOGS / f"home-ta-{tag}.jsonl", include_errors=True)
            center = initial_center(s)
            if center is None or s.stride != 5 or s.ensemble_seed is None:
                parser.error(f"Need an MT-06 Lift with an initial red cube observation in {tag}")
            xy = center.tolist()
            if args.recorded and s.targets is None:
                parser.error(f"Missing sent targets in {tag}")
            count = min(210, len(s.times))
            s = replace(s, times=s.times[:count], angles=s.angles[:count],
                        ages=s.ages[:(count+4)//5], command_ages=s.command_ages[:count])
            for mode in args.modes:
                row = dict(log=tag, **simulate(s, xy, mode=mode, split=args.split, seed=args.seed,
                                              recorded=args.recorded, lag=args.lag,
                                              suppress_close=args.suppress_close))
                print(json.dumps(row), file=stream, flush=True)
                ok = row["stable"] and not row["table_contact"] and (mode != "assist" or row["outcome"] == "complete")
                verdict = "PASS" if ok else "REVIEW"
                print(f"{verdict} · {tag} · {mode} · peak {row['peak_mm']:.1f} mm · "
                      f"stable {row['hold_s']:.2f} s · table contact {row['table_contact']} · "
                      f"{row['outcome']}", flush=True)


if __name__ == "__main__":
    main()
