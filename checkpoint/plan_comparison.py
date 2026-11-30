"""Matched wooden-pickaxe rollouts with a generated or fixed high-level list."""

import json
import sys
from pathlib import Path

import jax
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT
from .decision_audit import CNN, W, controller, digest, scores
from .decision_cases import acceptable
from .paired_decision import with_wood
from .planner import GOALS, MODEL, MODEL_REVISION, Planner
from .scene_pairs import scenes
from .tasks import FLAGS, STAGES, Action, decide, image_of
from .token_audit import LIST_PROMPT, measured, stop
from .wood_inputs import read_count

RECIPE = "Collect three wood. Place a crafting table. Craft a wooden pickaxe beside it."


def main(out):
    model = Planner()
    cnn, projection = controller(), np.load(W)
    templates = np.load(ROOT / "metrics/wood-templates.npy").astype(np.float32)
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    params = env.default_params
    render = jax.jit(env.get_obs)
    with (out / "plan-pairs.jsonl").open("x", buffering=1) as log:
        for seed in range(3008, 3016):
            rng, reset_key = jax.random.split(jax.random.key(seed))
            _, reset = env.reset(reset_key, params)
            starts = [("ordinary", reset, 0), ("supplied", with_wood(reset, 3), 0)]
            for group, (state, prev) in zip(
                ("before", "post"), scenes(env, reset, rng), strict=True
            ):
                starts.append((group, state, prev))
            for group, start, previous in starts:
                fork = group in ("before", "post")
                first = image_of(render(start))
                readout = f" Current inventory: {read_count(first, templates)} wood."
                generated, seconds = measured(
                    model, model.generate, first, LIST_PROMPT + readout, 20
                )
                for arm, plan, plan_s in (
                    ("generated", generated, seconds),
                    ("fixed", RECIPE, 0.0),
                ):
                    key, state, prev, frame = rng, start, previous, first
                    ids, turns = [], []
                    for tick in range(1 if fork else 32):
                        count = read_count(frame, templates)
                        context = plan + f". Current inventory: {count} wood"
                        _, token = model.prefix(frame, 0, context, ids)
                        ids.append(token)
                        vectors, _ = model.prefix(frame, 0, context, ids)
                        base = scores(cnn, frame, prev)
                        action = int((base + vectors[-1] @ projection).argmax())
                        event = {
                            "tick": tick,
                            "rgb": digest(frame.tobytes()),
                            "count": count,
                            "simulator_count": int(state.inventory.wood),
                            "ids": ids.copy(),
                            "text": model.tokenizer.decode(ids),
                            "action": Action(action).name,
                            "cnn_action": Action(int(base.argmax())).name,
                        }
                        if tick == 0:
                            prompt = (
                                GOALS[0]
                                + " Planned subgoals: "
                                + context
                                + ". Select the next subgoal. Choices: "
                                + ", ".join(STAGES)
                            )
                            choices = model.choice_scores(frame, prompt, STAGES)
                            event.update(
                                stage_probe=STAGES[int(np.argmax(choices))],
                                target_stage=STAGES[decide(state, 0)[0]],
                                acceptable=[
                                    Action(a).name for a in acceptable(env, state, key)
                                ],
                            )
                        if stop(model, token):
                            ids.clear()
                        key, sk = jax.random.split(key)
                        obs, state, _, done, _ = env.step(sk, state, action, params)
                        frame, prev = image_of(obs), action
                        goal = bool(state.achievements[FLAGS[2].value])
                        event.update(after=digest(frame.tobytes()), success=goal)
                        turns.append(event)
                        if goal or done:
                            break
                    print(
                        json.dumps(
                            {
                                "seed": seed,
                                "group": group,
                                "arm": arm,
                                "plan": plan,
                                "plan_s": plan_s,
                                "schedule": "TA",
                                "model": MODEL,
                                "revision": MODEL_REVISION,
                                "cnn": digest(CNN.read_bytes()),
                                "projection": digest(W.read_bytes()),
                                "success": goal,
                                "final_count": read_count(frame, templates),
                                "final_simulator_count": int(state.inventory.wood),
                                "turns": turns,
                            }
                        ),
                        file=log,
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
