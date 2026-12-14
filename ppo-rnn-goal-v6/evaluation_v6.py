"""Fixed episode-level evaluation panels and paired rollout records."""
import json
from pathlib import Path

import numpy as np

from collection import GOALS, SUCCESS, branch_source, make_trials
from collection_v6 import LAVA, diagnostics
from training import keys

REFERENCE = Path(__file__).with_name("validation_reference.json")

DETAILS = ("reasons", "damage", "death", "event", "match", "kl", "grass",
           "do_probability", "grass_attempt", "grass_drop")


def freeze(config, rollout, env, expert, rng):
    ids = np.arange(config.split_rounds * config.episodes_per_round)
    held = set(rng.choice(ids, max(1, round(len(ids) * 0.1)), replace=False))
    original = branch_source(rollout, env, expert, metadata=True)
    feasible, infeasible = [], []
    for episode in sorted(held):
        for row in original(episode, rng):
            (feasible if row[0].feasible else infeasible).append(row)
    validation = [feasible[i] for i in rng.choice(
        len(feasible), config.eval_trials, replace=len(feasible) < config.eval_trials)]
    validation_keys = keys(rng, len(validation))
    if config.episodes_per_round == 20 and config.split_rounds == 141 and config.eval_trials == 200:
        expected = json.loads(REFERENCE.read_text())
        if (sorted(held) != expected["held_out_episodes"]
                or [row[0].goal for row in validation] != expected["validation_goals"]
                or validation_keys.tolist() != expected["validation_keys"]):
            raise RuntimeError("Validation manifest differs from v4 job 1993588")

    panel_rng = np.random.default_rng(10000)
    fallback = [infeasible[i] for i in panel_rng.choice(
        len(infeasible), min(200, len(infeasible)), replace=False)]
    panel = []
    if config.panel_episodes:
        def all_feasible(_rng, feasible, completed, _paused):
            return ((int(index) + 1, True) for index in np.flatnonzero(feasible & ~completed))

        source = branch_source(rollout, env, expert, all_feasible, metadata=True)
        by_goal = [[] for _ in GOALS]
        for episode in range(10000, 10000 + config.panel_episodes):
            candidates = {}
            for row in source(episode, panel_rng):
                candidates.setdefault(row[0].goal, []).append(row)
            for goal, rows in candidates.items():
                by_goal[goal - 1].append(rows[panel_rng.integers(len(rows))])
        for rows in by_goal:
            panel.extend(rows[i] for i in panel_rng.choice(len(rows), min(100, len(rows)), replace=False))
    return ids, held, dict(validation=(validation, validation_keys),
                           fallback=(fallback, keys(panel_rng, len(fallback))),
                           panel=(panel, keys(panel_rng, len(panel))))


def manifest(panels):
    return {name: [dict(episode=int(episode), timestep=step, goal=branch.goal,
                        source=source, key=key.tolist())
                   for (branch, episode, step, source), key in zip(rows, trial_keys)]
            for name, (rows, trial_keys) in panels.items()}


def make_evaluator(env, policy, out):
    collect = make_trials(env, policy, 30, diagnostics)

    def evaluate(params, panel, name, mode):
        rows, trial_keys = panel
        if not rows:
            return {}
        branches = [row[0] for row in rows]
        goals = np.array([branch.goal for branch in branches])
        requests = np.zeros_like(goals) if mode == "neutral" else goals
        if mode == "permuted":
            # Use a fixed derangement of the 22 goal labels.
            order = np.random.default_rng(42).permutation(len(GOALS)) + 1
            mapping = dict(zip(order, np.roll(order, 1)))
            requests = np.array([mapping[goal] for goal in goals])
        results = list(collect(params, branches, trial_keys, mode != "neutral",
                               requests=requests))
        reached = np.concatenate([status for status, _ in results]) == SUCCESS
        lengths = np.concatenate([trace.lengths for _, (trace, _) in results])
        recorded = {key: np.concatenate([details[i] for _, (_, details) in results])
                    for i, key in enumerate(DETAILS)}
        first = recorded["event"].argmax(axis=1)
        recorded["first_event_success"] = recorded["match"][np.arange(len(rows)), first]
        np.savez_compressed(out / f"{name}-{mode}.npz", reached=reached, goals=goals,
                            requests=requests, lengths=lengths, keys=trial_keys,
                            episodes=[row[1] for row in rows], steps=[row[2] for row in rows],
                            **recorded)
        outcomes = {}
        for goal, definition in enumerate(GOALS, 1):
            chosen = goals == goal
            attempts = int(chosen.sum())
            successes = int(reached[chosen].sum())
            grass_steps = int(recorded["grass"][chosen].sum())
            outcomes[definition.id] = dict(
                grass_steps=grass_steps,
                grass_do_probability=(float(recorded["do_probability"][chosen].sum() / grass_steps)
                                      if grass_steps else None),
                grass_attempts=int(recorded["grass_attempt"][chosen].sum()),
                grass_drops=int(recorded["grass_drop"][chosen].sum()),
                attempts=attempts, successes=successes,
                                           success_rate=successes / attempts if attempts else None)
        rates = [row["success_rate"] for goal, row in outcomes.items()
                 if not goal.startswith("place_") and row["attempts"]]
        reasons = recorded["reasons"]
        return dict(success_rate=float(reached.mean()), successes=int(reached.sum()),
                    first_event_successes=int(recorded["first_event_success"].sum()),
                    nonplacement_macro=float(np.mean(rates)) if rates else None,
                    unsupported_goals=[goal for goal, row in outcomes.items() if not row["attempts"]],
                    deaths=int(recorded["death"].sum()), lava_entries=int(((reasons & LAVA) != 0).sum()),
                    invalid_actions=int(((reasons & ~np.uint8(LAVA)) != 0).sum()),
                    damage=float(recorded["damage"].sum()), teacher_kl=float(recorded["kl"].sum() / lengths.sum()),
                    grass_do_probability=float(recorded["do_probability"].sum() / max(recorded["grass"].sum(), 1)),
                    grass_attempts=int(recorded["grass_attempt"].sum()),
                    grass_drops=int(recorded["grass_drop"].sum()), outcomes=outcomes)

    return evaluate
