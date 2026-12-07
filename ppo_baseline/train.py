"""Train crafting tasks on training maps; select on dev, and reserve final maps for explicit evaluation."""
import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Achievement
from checkpoint.ppo import ActorCritic

GOAL = Achievement.MAKE_WOOD_PICKAXE.value
WOOD = Achievement.COLLECT_WOOD.value
TABLE = Achievement.PLACE_TABLE.value
TASKS = {
    "wood_pickaxe": (Achievement.MAKE_WOOD_PICKAXE.value, 32, 0),
    "stone_pickaxe": (Achievement.MAKE_STONE_PICKAXE.value, 72, 1),
    "wood_sword": (Achievement.MAKE_WOOD_SWORD.value, 32, None),
    "stone_sword": (Achievement.MAKE_STONE_SWORD.value, 72, None),
}
SPLITS = {"train": (2000, 2200), "dev": (3000, 3020), "final": (4000, 4040)}


@dataclass(frozen=True)
class Config:
    task: str = "wood_pickaxe"
    seed: int = 20
    envs: int = 8
    rollout: int = 64
    minibatch: int = 128
    epochs: int = 3
    horizon: int = 32
    reward: str = "goal"
    learning_rate: float = 2e-4
    bc_epochs: int = 0

    def validate(self):
        for name in ("envs", "rollout", "minibatch", "epochs", "horizon"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.envs * self.rollout % self.minibatch:
            raise ValueError("envs * rollout must be divisible by minibatch")
        if self.bc_epochs < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid BC epochs or learning rate")
        if self.task not in TASKS:
            raise ValueError("Unknown task")
        if self.bc_epochs and TASKS[self.task][2] is None:
            raise ValueError("Sword tasks have no matching BC demonstrations; use --bc-epochs 0")
        if self.reward not in ("goal", "stages"):
            raise ValueError("Unknown reward")


def pixels(obs):
    return jnp.clip(jnp.rint(obs * 255), 0, 255).astype(jnp.uint8)


def task_reward(before, after, mode, goal=GOAL):
    earned = after & ~before
    reward = earned[..., goal].astype(jnp.float32)
    if mode == "stages":
        reward += 0.1 * earned[..., WOOD] + 0.25 * earned[..., TABLE]
        if goal in (Achievement.MAKE_STONE_PICKAXE.value, Achievement.MAKE_STONE_SWORD.value):
            reward += 0.25 * earned[..., GOAL] + 0.25 * earned[..., Achievement.COLLECT_STONE.value]
    return reward


def advantages(rewards, values, done, last_value):
    # The action cap is a terminal finite-horizon task, not a time-limit truncation
    # of a continuing objective: no bootstrap across any episode boundary.
    def step(carry, transition):
        adv, next_value = carry
        reward, value, end = transition
        discount = 0.99 * (1 - end.astype(jnp.float32))
        adv = reward + discount * next_value - value + discount * 0.8 * adv
        return (adv, value), adv
    return jax.lax.scan(step, (jnp.zeros_like(last_value), last_value),
                        (rewards, values, done), reverse=True)[1]


class Learner:
    def __init__(self, config):
        self.config = c = config
        self.goal = TASKS[c.task][0]
        c.validate()
        self.env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
        self.params = self.env.default_params
        self.net = ActorCritic()
        self.reset = jax.jit(jax.vmap(self.reset_seed))
        self.step = jax.vmap(lambda k, s, a: self.env.step(k, s, a, self.params))
        self.update = jax.jit(self._update)
        self.evaluate = jax.jit(self._evaluate)

    def reset_seed(self, seed):
        # Same reset and turn-indexed RNG convention as checkpoint.collect.
        key, reset_key = jax.random.split(jax.random.PRNGKey(seed))
        obs, state = self.env.reset(reset_key, self.params)
        return pixels(obs), state, key

    def initial(self):
        c = self.config
        key, init_key, map_key = jax.random.split(jax.random.PRNGKey(c.seed), 3)
        seeds = jax.random.randint(map_key, (c.envs,), *SPLITS["train"])
        obs, states, env_keys = self.reset(seeds)
        trainer = TrainState.create(
            apply_fn=self.net.apply, params=self.net.init(init_key, obs),
            tx=optax.chain(optax.clip_by_global_norm(1),
                           optax.adam(c.learning_rate, eps=1e-5)))
        return trainer, obs, states, env_keys, jnp.zeros(c.envs, jnp.int32), key

    def _update(self, runner):
        c = self.config
        trainer, obs, states, env_keys, ticks, key = runner
        def rollout(carry, _):
            obs, states, env_keys, ticks, key = carry
            key, action_key, map_key = jax.random.split(key, 3)
            logits, value = self.net.apply(trainer.params, obs)
            lp = jax.nn.log_softmax(logits)
            action = jax.random.categorical(action_key, logits)
            split = jax.vmap(jax.random.split)(env_keys)
            env_keys, step_keys = split[:, 0], split[:, 1]
            actual, following, _, dead, _ = self.step(step_keys, states, action)
            success = following.achievements[:, self.goal]
            done = dead | success | (ticks + 1 >= c.horizon)
            earned = following.achievements & ~states.achievements
            reward = task_reward(states.achievements, following.achievements, c.reward, self.goal)
            transition = (obs, action, lp[jnp.arange(c.envs), action], value,
                          reward, done, success, earned[:, WOOD], earned[:, TABLE])
            actual = pixels(actual)
            def fresh(_):
                seeds = jax.random.randint(map_key, (c.envs,), *SPLITS["train"])
                new_obs, starts, new_keys = self.reset(seeds)
                def choose(x, y):
                    return jnp.where(done.reshape((c.envs,) + (1,) * (x.ndim - 1)), x, y)
                return (choose(new_obs, actual), jax.tree.map(choose, starts, following),
                        choose(new_keys, env_keys))
            obs, states, env_keys = jax.lax.cond(
                jnp.any(done), fresh, lambda _: (actual, following, env_keys), None)
            return (obs, states, env_keys, jnp.where(done, 0, ticks + 1), key), transition

        (obs, states, env_keys, ticks, key), data = jax.lax.scan(
            rollout, (obs, states, env_keys, ticks, key), None, length=c.rollout)
        frames, actions, old_lp, values, rewards, done, success, wood, table = data
        adv = advantages(rewards, values, done, self.net.apply(trainer.params, obs)[1])
        batch_size = c.envs * c.rollout
        batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]),
                             (frames, actions, old_lp, values, adv, adv + values))
        def loss(weights, mb):
            frames, actions, old_lp, old_v, adv, target = mb
            logits, value = self.net.apply(weights, frames)
            lp = jax.nn.log_softmax(logits)
            log_ratio = lp[jnp.arange(c.minibatch), actions] - old_lp
            ratio = jnp.exp(log_ratio)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, .8, 1.2) * adv).mean()
            clipped = old_v + jnp.clip(value - old_v, -.2, .2)
            critic = .5 * jnp.maximum((value - target)**2, (clipped - target)**2).mean()
            entropy = -(jnp.exp(lp) * lp).sum(-1).mean()
            kl = ((ratio - 1) - log_ratio).mean()
            return actor + .5 * critic - .01 * entropy, jnp.array([actor, critic, entropy, kl])
        def optimize(trainer, indices):
            mb = jax.tree.map(lambda x: x[indices], batch)
            (objective, stats), grad = jax.value_and_grad(loss, has_aux=True)(trainer.params, mb)
            return trainer.apply_gradients(grads=grad), jnp.concatenate((objective[None], stats))
        key, shuffle = jax.random.split(key)
        indices = jax.vmap(lambda k: jax.random.permutation(k, batch_size))(
            jax.random.split(shuffle, c.epochs)).reshape((-1, c.minibatch))
        trainer, losses = jax.lax.scan(optimize, trainer, indices)
        metrics = jnp.concatenate((jnp.array([success.sum(), done.sum(), wood.sum(), table.sum()]),
                                   losses.mean(0)))
        return (trainer, obs, states, env_keys, ticks, key), metrics

    def _evaluate(self, weights, seeds):
        obs, states, keys = self.reset(seeds)
        size = len(seeds)
        def step(carry, _):
            obs, states, keys, ended, wins, lengths, flags = carry
            action = self.net.apply(weights, obs)[0].argmax(-1)
            split = jax.vmap(jax.random.split)(keys)
            keys, step_keys = split[:, 0], split[:, 1]
            obs, states, _, dead, _ = self.step(step_keys, states, action)
            won = states.achievements[:, self.goal]
            active = ~ended
            flags |= states.achievements & active[:, None]
            return (pixels(obs), states, keys, ended | dead | won,
                    wins | (won & active), lengths + active, flags), None
        initial = (obs, states, keys, jnp.zeros(size, bool), jnp.zeros(size, bool),
                   jnp.zeros(size, jnp.int32), jnp.zeros_like(states.achievements))
        final, _ = jax.lax.scan(step, initial, None, length=self.config.horizon)
        return final[4], final[5], final[6]


def evaluate(learner, weights, split, batch_size=4):
    seeds = np.arange(*SPLITS[split], dtype=np.int32)
    rows = []
    for start in range(0, len(seeds), batch_size):
        chunk = seeds[start:start + batch_size]
        wins, lengths, flags = jax.device_get(learner.evaluate(weights, chunk))
        rows.extend(dict(seed=int(seed), success=bool(win), steps=int(length),
                         wood=bool(f[WOOD]), table=bool(f[TABLE]))
                    for seed, win, length, f in zip(chunk, wins, lengths, flags))
    rate = sum(r["success"] for r in rows) / len(rows)
    # Wilson interval; descriptive for this fixed set of held-out maps.
    n, z = len(rows), 1.96
    center = (rate + z*z/(2*n)) / (1 + z*z/n)
    radius = z * math.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return dict(split=split, task=learner.config.task, horizon=learner.config.horizon, episodes=rows, success_rate=rate,
                wilson_95=[max(0.0, center-radius), min(1.0, center+radius)], greedy=True)


def atomic_bytes(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def warm_start(trainer, epochs, seed, task):
    """Optional BC initialization. Only matching pickaxe training shards, RGB -> action."""
    from checkpoint.bc import shards
    rng = np.random.default_rng(seed)
    @jax.jit
    def fit(trainer, rgb, action):
        def loss(weights):
            logits, _ = trainer.apply_fn(weights, rgb)
            return optax.softmax_cross_entropy_with_integer_labels(logits, action).mean()
        value, grad = jax.value_and_grad(loss)(trainer.params)
        return trainer.apply_gradients(grads=grad), value
    for epoch in range(epochs):
        losses = []
        for shard in shards("train"):
            lo, hi = SPLITS["train"]
            if np.any(shard["paired"]) or np.any((shard["seed"] < lo) | (shard["seed"] >= hi)):
                raise ValueError("BC requires ordinary training maps only")
            idx = np.flatnonzero(shard["task"] == TASKS[task][2])
            rng.shuffle(idx)
            for start in range(0, len(idx), 128):
                batch = idx[start:start + 128]
                trainer, loss = fit(trainer, shard["rgb"][batch], shard["action"][batch])
                losses.append(float(loss))
        if not losses:
            raise ValueError("No matching training demonstrations found")
        print(json.dumps(dict(bc_epoch=epoch+1, loss=float(np.mean(losses)))), flush=True)
    # PPO starts with fresh optimizer moments; the critic has not been trained by BC.
    return trainer.replace(step=0, opt_state=trainer.tx.init(trainer.params))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2_000_000, help="Total target, including resumed steps")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--evaluate", choices=["dev", "final"])
    p.add_argument("--checkpoint", choices=["best", "latest"], default="best")
    for name, field in Config.__dataclass_fields__.items():
        p.add_argument("--" + name.replace("_", "-"), type=type(field.default), default=None if name == "horizon" else field.default)
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.save_every) < 1:
        p.error("steps and save/evaluation intervals must be positive")
    if args.task not in TASKS:
        p.error(f"task must be one of {list(TASKS)}")
    if args.horizon is None:
        args.horizon = TASKS[args.task][1]
    out = args.out
    if args.evaluate:
        config = Config(**json.loads((out / "config.json").read_text()))
    else:
        config = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__})
    config.validate()
    if args.require_gpu and jax.devices()[0].platform != "gpu":
        raise RuntimeError("No JAX GPU backend. Select a GPU runtime and check the installation.")
    learner = Learner(config)
    if args.evaluate:
        raw = serialization.msgpack_restore((out / (args.checkpoint + ".msgpack")).read_bytes())
        result = evaluate(learner, raw["runner"]["0"]["params"], args.evaluate)
        result.update(update=int(raw["update"]), checkpoint=args.checkpoint)
        atomic_bytes(out / f"eval-{args.evaluate}-{args.checkpoint}.json",
                     json.dumps(result, indent=2).encode())
        print(json.dumps(result), flush=True)
        return
    latest = out / "latest.msgpack"
    if args.resume:
        saved = json.loads((out / "config.json").read_text())
        if saved != asdict(config):
            raise ValueError("Resume requires identical training configuration")
        if not latest.exists():
            raise FileNotFoundError(latest)
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory or use --resume")
    out.mkdir(parents=True, exist_ok=True)
    runner = learner.initial()
    state = dict(runner=runner, update=0, best_rate=-1.0)
    if args.resume:
        state = serialization.from_bytes(state, latest.read_bytes())
        runner = jax.tree.map(jnp.asarray, state["runner"])
    else:
        (out / "config.json").write_text(json.dumps(asdict(config), indent=2))
        versions = {p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "flax", "optax", "craftax", "numpy")}
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (out / "provenance.json").write_text(json.dumps(dict(versions=versions, revision=revision, working_tree_dirty=dirty,
            devices=[str(d) for d in jax.devices()], algorithm="BC+PPO" if config.bc_epochs else "PPO",
            train_seeds=SPLITS["train"], dev_seeds=SPLITS["dev"], horizon=config.horizon), indent=2))
        if config.bc_epochs:
            runner = (warm_start(runner[0], config.bc_epochs, config.seed, config.task), *runner[1:])
    if not args.resume:
        atomic_bytes(latest, serialization.to_bytes(dict(runner=runner, update=0, best_rate=-1.0)))
    batch = config.envs * config.rollout
    target = math.ceil(args.steps / batch)
    best_rate = float(state["best_rate"])
    print(f"Starting at update {state['update']}; target {target}; {jax.devices()}", flush=True)
    for update in range(int(state["update"]) + 1, target + 1):
        started = time.monotonic()
        runner, metrics = jax.block_until_ready(learner.update(runner))
        elapsed = time.monotonic() - started
        values = np.asarray(metrics)
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite PPO metrics: {values}")
        row = dict(update=update, steps=update*batch, seconds=elapsed, steps_per_second=batch/elapsed)
        row.update(zip(["successes", "episodes", "wood", "tables", "loss", "actor_loss",
                        "value_loss", "entropy", "approx_kl"], values.tolist()))
        if update % args.eval_every == 0 or update == target:
            result = evaluate(learner, runner[0].params, "dev")
            result.update(update=update, steps=update*batch)
            row["dev_success_rate"] = result["success_rate"]
            atomic_bytes(out / f"dev-{update:07d}.json", json.dumps(result, indent=2).encode())
            if result["success_rate"] > best_rate:
                best_rate = result["success_rate"]
                atomic_bytes(out / "best.msgpack", serialization.to_bytes(
                    dict(runner=runner, update=update, best_rate=best_rate)))
        if update % args.save_every == 0 or update % args.eval_every == 0 or update == target:
            atomic_bytes(latest, serialization.to_bytes(dict(runner=runner, update=update, best_rate=best_rate)))
        with (out / "metrics.jsonl").open("a") as fp:
            fp.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
