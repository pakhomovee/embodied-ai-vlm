"""Single-process Classic pixel PPO. Goal reward, GAE, clipped actor and critic."""

import argparse
import json
from pathlib import Path
import resource
import subprocess
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
import psutil
from flax import linen as nn, serialization
from flax.training.train_state import TrainState
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Achievement

try:
    from .bc import Encoder
except ImportError:
    from bc import Encoder


class ActorCritic(nn.Module):
    @nn.compact
    def __call__(self, rgb):
        x = Encoder()(rgb)
        return nn.Dense(17)(x), nn.Dense(1)(x)[..., 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, choices=[4, 8, 16], default=4)
    parser.add_argument(
        "--updates", type=int, default=1, help="Timed updates after one warmup"
    )
    parser.add_argument("--cpu", action="store_true", help="Explicit CPU validation")
    parser.add_argument("--out", default="ppo-smoke")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reward", choices=["goal", "stages"], default="goal")
    args = parser.parse_args()
    device = jax.devices()[0]
    if not args.cpu and (device.platform != "gpu" or "T4" not in device.device_kind):
        raise RuntimeError(f"Expected T4, got {device.device_kind} ({device.platform})")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    file = out / "runner.msgpack"
    if file.exists() and not args.resume:
        raise ValueError("Choose a new output directory or use --resume")
    n = args.envs
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    params = env.default_params.replace(max_timesteps=32)
    reset = jax.vmap(lambda k: env.reset(k, params))
    step = jax.vmap(lambda k, s, a: env.step(k, s, a, params))
    key = jax.random.PRNGKey(20)
    key, reset_key, param_key = jax.random.split(key, 3)
    obs, states = jax.jit(reset)(jax.random.split(reset_key, n))
    assert obs.shape == (n, 63, 63, 3) and env.num_actions == 17
    rgb = lambda x: jnp.rint(x * 255).astype(jnp.uint8)
    net = ActorCritic()
    trainer = TrainState.create(
        apply_fn=net.apply,
        params=net.init(param_key, rgb(obs)),
        tx=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(2e-4, eps=1e-5)),
    )
    runner = trainer, rgb(obs), states, key
    if args.resume:
        latest = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
        if latest.get("reward", "goal") != args.reward:
            raise ValueError("Resume requires the same training objective")
        runner = jax.tree.map(
            jnp.asarray, serialization.from_bytes(runner, file.read_bytes())
        )
        assert runner[1].shape == (n, 63, 63, 3)
    assert all(
        x.devices() == {device} for x in jax.tree.leaves((runner[0].params, runner[1]))
    )

    def policy(weights, obs):
        logits, val = net.apply(weights, obs)
        return jax.nn.log_softmax(logits), val

    def update(runner):
        trainer, obs, states, key = runner

        def rollout(carry, _):
            obs, states, key = carry
            key, ak, sk, rk = jax.random.split(key, 4)
            logp, val = policy(trainer.params, obs)
            a = jax.random.categorical(ak, logp)
            actual, following, _, dead, _ = step(jax.random.split(sk, n), states, a)
            success = following.achievements[:, Achievement.MAKE_WOOD_PICKAXE.value]
            done = dead | success
            previous_flags = states.achievements
            earned = following.achievements & ~previous_flags
            wood = earned[:, Achievement.COLLECT_WOOD.value]
            table = earned[:, Achievement.PLACE_TABLE.value]
            reward = success.astype(jnp.float32)
            if args.reward == "stages":
                reward = reward + 0.1 * wood + 0.25 * table

            def fresh(_):
                resets, starts = reset(jax.random.split(rk, n))

                def choose(x, y):
                    return jnp.where(done.reshape((n,) + (1,) * (x.ndim - 1)), x, y)

                return choose(resets, actual), jax.tree.map(choose, starts, following)

            following_obs, following = jax.lax.cond(
                jnp.any(done), fresh, lambda _: (actual, following), None
            )
            return (rgb(following_obs), following, key), (
                obs,
                a,
                logp[jnp.arange(n), a],
                val,
                success,
                done,
                reward,
                wood,
                table,
            )

        (obs, states, key), rollout_data = jax.lax.scan(
            rollout, (obs, states, key), None, length=64
        )
        frames, actions, old_log, values, success, done, rewards, wood, table = (
            rollout_data
        )

        def gae(carry, data):
            adv, next_v = carry
            r, v, end = data
            discount = 0.99 * (1.0 - end)
            adv = r + discount * next_v - v + discount * 0.8 * adv
            return (adv, v), adv

        _, advantages = jax.lax.scan(
            gae,
            (jnp.zeros(n), policy(trainer.params, obs)[1]),
            (rewards, values, done),
            reverse=True,
        )
        data = jax.tree.map(
            lambda x: x.reshape((64 * n,) + x.shape[2:]),
            (frames, actions, old_log, values, advantages, advantages + values),
        )

        def loss(weights, mb):
            pixels, a, old, old_v, adv, targets = mb
            lp, v = policy(weights, pixels)
            ratio = jnp.exp(lp[jnp.arange(128), a] - old)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv).mean()
            clipped = old_v + jnp.clip(v - old_v, -0.2, 0.2)
            value = (
                0.5 * jnp.maximum((v - targets) ** 2, (clipped - targets) ** 2).mean()
            )
            entropy = -(jnp.exp(lp) * lp).sum(-1).mean()
            return actor + 0.5 * value - 0.01 * entropy

        def optimize(trainer, indices):
            mb = jax.tree.map(lambda x: x[indices], data)
            objective, grad = jax.value_and_grad(loss)(trainer.params, mb)
            return trainer.apply_gradients(grads=grad), objective

        key, shuffle = jax.random.split(key)
        idx = jax.vmap(lambda k: jax.random.permutation(k, 64 * n))(
            jax.random.split(shuffle, 3)
        )
        trainer, losses = jax.lax.scan(optimize, trainer, idx.reshape((-1, 128)))
        return (trainer, obs, states, key), (
            success.sum(),
            done.sum(),
            losses.mean(),
            wood.sum(),
            table.sum(),
        )

    start = time.perf_counter()
    compiled = jax.jit(update).lower(runner).compile()
    compile_s = time.perf_counter() - start
    history = []
    start = time.perf_counter()
    runner, warm = jax.block_until_ready(compiled(runner))
    warm_s = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(args.updates):
        runner, metrics = compiled(runner)
        history.append(metrics)
    jax.block_until_ready((runner, history))
    seconds = time.perf_counter() - start
    rows = np.array(history).tolist()
    assert np.isfinite(rows).all()
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(serialization.to_bytes(runner))
    tmp.replace(file)
    restored = jax.device_put(
        serialization.from_bytes(runner, file.read_bytes()), device
    )
    # Deserialization produces NumPy leaves. Place both runners on the same
    # device so uint8 normalization and convolutions take the identical path.
    snapshot_equal = all(
        np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(runner), jax.tree.leaves(restored))
    )
    predict = jax.jit(lambda p, x: net.apply(p, x)[0])
    expected = np.asarray(predict(runner[0].params, runner[1]))
    actual = np.asarray(predict(restored[0].params, restored[1]))
    delta = float(np.max(np.abs(expected - actual)))
    exact_logits = np.array_equal(expected, actual)
    same_actions = np.array_equal(expected.argmax(-1), actual.argmax(-1))
    print(
        "Reload check",
        dict(
            snapshot_equal=snapshot_equal,
            max_abs_delta=delta,
            actions_equal=same_actions,
        ),
        flush=True,
    )
    assert snapshot_equal and same_actions and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    report = dict(
        envs=n,
        device=device.device_kind,
        platform=device.platform,
        compile_s=compile_s,
        warm_s=warm_s,
        warm_metrics=np.array(warm).tolist(),
        timed_s=seconds,
        transitions_per_s=n * 64 * args.updates / seconds,
        timed_updates=rows,
        reward=args.reward,
        columns=[
            "native_wood_pickaxe",
            "completed_episodes",
            "ppo_loss",
            "new_wood",
            "new_tables",
        ],
        host_ram_bytes=psutil.virtual_memory().total,
        host_peak_kib=resource.getrusage(0).ru_maxrss,
        allocator=device.memory_stats(),
        cumulative_optimizer_steps=int(runner[0].step),
        params_and_pixels_verified=True,
        reload_equal=bool(exact_logits),
        reload_actions_equal=bool(same_actions),
        reload_snapshot_equal=bool(snapshot_equal),
        reload_max_abs_delta=delta,
    )
    if device.platform == "gpu":
        report["nvidia_smi"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    with (out / "metrics.jsonl").open("a") as fp:
        fp.write(json.dumps(report) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
