"""Save one greedy development episode as a GIF plus native achievement result."""
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import jax
import numpy as np
from flax import serialization
from .train import Config, Learner, SPLITS, pixels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="Training output directory")
    p.add_argument("--seed", type=int, default=3000)
    args = p.parse_args()
    if args.seed not in range(*SPLITS["dev"]):
        p.error("Replay is limited to development seeds 3000–3019")
    config = Config(**json.loads((args.out / "config.json").read_text()))
    learner = Learner(config)
    saved = serialization.msgpack_restore((args.out / "best.msgpack").read_bytes())
    weights = saved["runner"]["0"]["params"]
    predict = jax.jit(lambda obs: learner.net.apply(weights, obs[None])[0].argmax())
    obs, state, key = learner.reset_seed(args.seed)
    frames, actions = [np.asarray(obs)], []
    won = False
    for _ in range(config.horizon):
        action = predict(obs)
        key, step_key = jax.random.split(key)
        actual, state, _, dead, _ = learner.env.step(step_key, state, action, learner.params)
        obs = pixels(actual)
        frames.append(np.asarray(obs))
        actions.append(int(action))
        won = bool(state.achievements[learner.goal])
        if won or bool(dead):
            break
    stem = args.out / f"replay-dev-{args.seed}"
    imageio.mimsave(stem.with_suffix('.gif'), [np.repeat(np.repeat(f, 4, 0), 4, 1) for f in frames],
                   duration=250, loop=0)
    result = dict(task=config.task, seed=args.seed, success=won, steps=len(actions),
                  actions=actions, checkpoint_update=int(saved['update']))
    stem.with_suffix('.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
