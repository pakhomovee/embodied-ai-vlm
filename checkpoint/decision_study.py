"""Additional T4 trials for the reset, post-placement and partial-token comparisons."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT, initial, serialization
from .paired_decision import with_wood
from .planner import GOALS, Planner
from .scene_pairs import scenes
from .tasks import Action, FLAGS, STAGES, decide, image_of
from .wood_inputs import augmented, read_count

QUESTION = GOALS[0] + " Select the next subgoal. Choices: " + ", ".join(STAGES)
COUNT = "How much wood is the player carrying? Choose 0 or 3."
RULE = " A table costs two wood. Reserve one more wood for the pickaxe. Gather until you have three, then place the table if there is no table nearby."


def main(out):
    model = Planner()
    templates = np.load(ROOT / "metrics/wood-templates.npy").astype(np.float32)
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)

    def trial(frame, mode, wood, count=False):
        prompt = COUNT if count else QUESTION
        if mode == "crop":
            frame = augmented(frame)
        if mode in ("reader", "given", "rule"):
            value = wood if mode in ("given", "rule") else read_count(frame, templates)
            prompt += f". Current inventory: {value} wood."
        if mode == "rule":
            prompt += RULE
        choices = ["0", "3"] if count else STAGES
        scores = model.choice_scores(frame, prompt, choices)
        return dict(prediction=choices[int(np.argmax(scores))], scores=scores)

    def emit(name, **row):
        with (out / f"{name}.jsonl").open("a") as f:
            print(json.dumps(row), file=f)

    # Job 9 covers seeds 3000-3007. The remaining development maps permit a
    # complete within-map comparison without rerunning any queued trial.
    pair_scores = {mode: 0 for mode in ("screen", "crop", "reader", "given", "rule")}
    count_pairs = {mode: 0 for mode in ("screen", "crop", "reader")}
    for seed in range(3008, 3020):
        _, rk = jax.random.split(jax.random.key(seed))
        _, state = env.reset(rk, env.default_params)
        for mode in pair_scores:
            correct, counted = [], []
            for wood in (0, 3):
                frame = image_of(render(with_wood(state, wood)))
                result = trial(frame, mode, wood)
                reading = read_count(frame, templates)
                count_trial = (
                    trial(frame, mode, wood, True)
                    if mode in ("screen", "crop")
                    else None
                )
                correct.append(result["prediction"] == STAGES[int(wood == 3)])
                if mode in count_pairs:
                    counted.append(
                        int(count_trial["prediction"] if count_trial else reading)
                        == wood
                    )
                emit(
                    "reset",
                    seed=seed,
                    wood=wood,
                    mode=mode,
                    stage=result,
                    reader=reading,
                    count_trial=count_trial,
                )
            pair_scores[mode] += int(all(correct))
            if counted:
                count_pairs[mode] += int(all(counted))
    # Require both tasks to switch on every development pair for crop adoption.
    # Otherwise compare deployable formats by stage pairs, preferring the
    # original screenshot on a tie and using count pairs as a second criterion.
    mode = (
        "crop"
        if pair_scores["crop"] == count_pairs["crop"] == 12
        else max(
            ("screen", "crop", "reader"), key=lambda m: (pair_scores[m], count_pairs[m])
        )
    )
    emit("selection", mode=mode, pair_scores=pair_scores, count_pairs=count_pairs)
    expert = serialization.from_bytes(
        initial("gated-expert", 7),
        (ROOT / "jobs/gated-expert/state.msgpack").read_bytes(),
    )
    cnn = serialization.from_bytes(
        initial("cnn", 7), (ROOT / "jobs/cnn/state.msgpack").read_bytes()
    )
    projection = np.load(ROOT / "metrics/partial-plan/projection.npy")

    def logits(policy, frame, prev, stage):
        values, _ = policy.apply_fn(
            policy.params,
            np.asarray(frame)[None],
            jnp.array([prev]),
            jnp.array([0]),
            jnp.array([stage]),
            jnp.zeros((1, 128)),
        )
        return np.asarray(values[0])

    def reset(seed):
        key, rk = jax.random.split(jax.random.key(seed))
        return key, env.reset(rk, env.default_params)[1]

    for seed in range(6100, 6108):
        _, state = reset(seed)
        for wood in (0, 3):
            frame = image_of(render(with_wood(state, wood)))
            emit(
                "confirmation",
                seed=seed,
                wood=wood,
                mode=mode,
                stage=trial(frame, mode, wood),
                count=trial(frame, mode, wood, True)
                if mode in ("screen", "crop")
                else read_count(frame, templates),
            )

    # One initial list per scene, identical for all three branches. Synchronize
    # before recording timing and branch from exactly the same state and key.
    for seed in range(6200, 6220):
        key, state = reset(seed)
        # Three wood makes both collecting an extra log and placing a
        # table feasible. Score at the first lead-in state where their
        # teacher moves diverge, verifying both native achievements.
        state0, prev0 = with_wood(state, 3), Action.NOOP.value
        for _ in range(16):
            placement = decide(state0, 0)[1]
            gather = decide(with_wood(state0, 0), 0)[1]
            if placement != gather:
                break
            if placement == Action.PLACE_TABLE:
                break
            key, sk = jax.random.split(key)
            _, state0, _, done, _ = env.step(
                sk, state0, placement.value, env.default_params
            )
            prev0 = placement.value
            if done:
                break
        verified = []
        for collecting in (True, False):
            branch, rng = state0, key
            for _ in range(16):
                action = decide(with_wood(branch, 0) if collecting else branch, 0)[1]
                rng, sk = jax.random.split(rng)
                _, branch, _, done, _ = env.step(
                    sk, branch, action.value, env.default_params
                )
                if branch.achievements[FLAGS[0 if collecting else 1].value]:
                    verified.append(action.name)
                    break
                if done:
                    break
        if placement == gather or len(verified) != 2:
            emit("ineligible", seed=seed)
            continue
        frame = image_of(render(state0))
        plan = model.generate(frame, GOALS[0] + " Give a short list of subgoals.", 20)
        ids = []
        elapsed = 0.0
        for length in range(3):
            model.torch.cuda.synchronize()
            start = perf_counter()
            vectors, token = model.prefix(frame, 0, plan, ids)
            model.torch.cuda.synchronize()
            increment = perf_counter() - start
            elapsed += increment
            state, prev, rng = state0, prev0, key
            turns = []
            for _ in range(2):
                obs = image_of(render(state))
                action = int(
                    (logits(cnn, obs, prev, 0) + vectors[-1] @ projection).argmax()
                )
                stage, teacher = decide(state, 0)
                rng, sk = jax.random.split(rng)
                _, state, _, done, _ = env.step(sk, state, action, env.default_params)
                turns.append(
                    dict(
                        action=Action(action).name,
                        teacher=teacher.name,
                        stage=STAGES[stage],
                        frame=hashlib.sha256(obs.tobytes()).hexdigest(),
                        after=hashlib.sha256(
                            image_of(render(state)).tobytes()
                        ).hexdigest(),
                        wood=int(state.inventory.wood),
                        position=np.asarray(state.player_position).tolist(),
                        flags=np.asarray(state.achievements)[
                            [f.value for f in FLAGS]
                        ].tolist(),
                    )
                )
                prev = action
                if done or state.achievements[FLAGS[2].value]:
                    break
            emit(
                "prefix",
                seed=seed,
                plausible=[placement.name, gather.name],
                previous=prev0,
                ids=list(ids),
                text=model.tokenizer.decode(ids),
                plan=plan,
                incremental_s=increment,
                total_prefix_s=elapsed,
                turns=turns,
            )
            ids.append(token)

    for seed in range(3000, 3020):
        key, reset_state = reset(seed)
        for state, prev in scenes(env, reset_state, key):
            turns, rng = [], key
            for _ in range(32):
                frame = image_of(render(state))
                result = trial(frame, mode, None)
                stage = STAGES.index(result["prediction"])
                action = int(logits(expert, frame, prev, stage).argmax())
                turns.append(
                    dict(
                        stage=stage,
                        teacher=decide(state, 0)[0],
                        prev=prev,
                        action=action,
                        rgb_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                    )
                )
                rng, sk = jax.random.split(rng)
                _, state, _, done, _ = env.step(sk, state, action, env.default_params)
                prev = action
                if done or state.achievements[FLAGS[2].value]:
                    break
            emit(
                "scene",
                seed=seed,
                mode=mode,
                turns=turns,
                success=bool(state.achievements[FLAGS[2].value]),
            )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
