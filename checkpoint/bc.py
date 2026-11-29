"""FP32 offline cloning. A shard contains pixels and separately named teacher labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn, serialization
from flax.training.train_state import TrainState

ROOT = Path(__file__).parent


class Encoder(nn.Module):
    @nn.compact
    def __call__(self, rgb):
        x = rgb.astype(jnp.float32) / 255
        for channels, stride in [(32, 3), (64, 2), (64, 2)]:
            x = nn.relu(nn.Conv(channels, (3, 3), strides=(stride, stride))(x))
        return nn.relu(nn.Dense(128)(x.reshape((*x.shape[:-3], -1))))


class Policy(nn.Module):
    kind: str

    @nn.compact
    def __call__(self, rgb, previous, task, stage, hidden):
        x = jnp.concatenate(
            [Encoder()(rgb), jax.nn.one_hot(previous, 17), jax.nn.one_hot(task, 2)],
            axis=-1,
        )
        if self.kind in ("expert", "gated-expert"):
            x = jnp.concatenate([x, jax.nn.one_hot(stage, 6)], axis=-1)
        if self.kind == "gru":
            cell = nn.GRUCell(features=128)
            hidden, x = cell(hidden, x)
        logits = nn.Dense(17)(x)
        if self.kind == "gated-expert":
            residual = nn.Dense(6 * 17, kernel_init=nn.initializers.zeros)(x)
            gated = residual.reshape((*stage.shape, 6, 17))
            logits += jnp.sum(gated * jax.nn.one_hot(stage, 6)[..., None], axis=-2)
        return logits, hidden


def initial(kind, seed):
    model = Policy(kind)
    z = jnp.zeros(1, dtype=jnp.int32)
    weights = model.init(
        jax.random.key(seed),
        jnp.zeros((1, 63, 63, 3), jnp.uint8),
        z,
        z,
        z,
        jnp.zeros((1, 128)),
    )
    return TrainState.create(apply_fn=model.apply, params=weights, tx=optax.adam(0.001))


def shards(split):
    for item in json.loads((ROOT / "metrics" / f"{split}.json").read_text())["shards"]:
        file = Path(os.environ.get("CRAFTAX_DATA_ROOT", ROOT)) / item["path"]
        with file.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Checksum mismatch: {file}")
        with np.load(file) as data:
            yield {k: data[k] for k in data.files}


def training_shards(period):
    """Hold each subgoal for the same number of actions as at deployment."""
    last = None
    for shard in shards("train"):
        if period > 1:
            supplied = shard["label_stage"].copy()
            for i, tick in enumerate(shard["tick"]):
                if tick % period == 0:
                    last = supplied[i]
                if last is None:
                    raise ValueError("Missing episode prefix for held instruction")
                supplied[i] = last
            shard["label_stage"] = supplied
        yield shard


def sequences(split):
    # Reassemble the single episode that can straddle adjacent on-disk shards.
    carry = None
    for d in shards(split):
        if carry:
            d = {k: np.concatenate([carry[k], v]) for k, v in d.items()}
        start = 0
        for end in np.flatnonzero(d["end"]):
            yield {k: v[start : end + 1] for k, v in d.items()}
            start = end + 1
        carry = {k: v[start:] for k, v in d.items()} if start < len(d["end"]) else None
    if carry:
        raise ValueError("Incomplete final episode")


@jax.jit
def update(state, batch, hidden, mask):
    def objective(params):
        def one(h, x):
            logits, h = state.apply_fn(params, *x[:4], h)
            return h, optax.softmax_cross_entropy_with_integer_labels(logits, x[4])

        h, losses = jax.lax.scan(one, hidden, batch)
        return (losses * mask).sum() / mask.sum(), h

    (loss, h), grads = jax.value_and_grad(objective, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), loss, h


KEYS = ["rgb", "previous", "task", "label_stage", "action"]


def fit(args):
    started = time.monotonic()
    rng = np.random.default_rng(7)
    state = initial(args.kind, 7)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "state.msgpack"
    if args.resume:
        state = serialization.from_bytes(state, ckpt.read_bytes())
    elif ckpt.exists():
        raise ValueError("Choose a fresh output directory or resume.")
    losses = []

    @jax.jit
    def advance(params, batch):
        def step(h, x):
            return state.apply_fn(params, *x, h)[1], None

        return jax.lax.scan(step, jnp.zeros((16, 128)), batch)[0]

    for epoch in range(args.epochs):
        if args.kind == "gru":
            episodes = []

            def train_group(state, group):
                length = max(len(e["tick"]) for e in group)
                length = ((length + 15) // 16) * 16
                mask = np.zeros((length, 16), np.float32)
                arrays = [
                    np.zeros((length, 16, *group[0][k].shape[1:]), group[0][k].dtype)
                    for k in KEYS
                ]
                for i, e in enumerate(group):
                    n = len(e["tick"])
                    mask[:n, i] = 1
                    for k, a in zip(KEYS, arrays):
                        a[:n, i] = e[k]
                for t in range(0, length, 16):
                    # Recompute exact prefix under current weights after each optimizer step.
                    h = (
                        advance(state.params, [a[:t] for a in arrays[:4]])
                        if t
                        else jnp.zeros((16, 128))
                    )
                    state, loss, _ = update(
                        state, [a[t : t + 16] for a in arrays], h, mask[t : t + 16]
                    )
                    losses.append(float(loss))
                return state

            for episode in sequences("train"):
                episodes.append(episode)
                if len(episodes) == 16:
                    state = train_group(state, episodes)
                    episodes.clear()
            if episodes:
                state = train_group(state, episodes)
        else:
            for d in training_shards(args.subgoal_period):
                n = len(d["tick"])
                if args.overfit:
                    n = 64
                idx = rng.permutation(n)
                if args.balanced:
                    counts = np.bincount(d["label_stage"])
                    p = 1 / counts[d["label_stage"]]
                    idx = rng.choice(n, n, p=p / p.sum())
                for start in range(0, n, 64):
                    selection = idx[start : start + 64]
                    mask = np.arange(64) < len(selection)
                    selection = np.resize(selection, 64)
                    state, loss, _ = update(
                        state,
                        [d[k][selection][None] for k in KEYS],
                        jnp.zeros((64, 128)),
                        mask[None],
                    )
                    losses.append(float(loss))
                if args.overfit:
                    break
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_bytes(serialization.to_bytes(state))
        tmp.replace(ckpt)
        print(epoch, float(np.mean(losses[-20:])), flush=True)
    restored = serialization.from_bytes(initial(args.kind, 7), ckpt.read_bytes())
    d = next(training_shards(args.subgoal_period))
    inputs = [d[k][:64] for k in KEYS[:4]] + [jnp.zeros((64, 128))]
    logits = state.apply_fn(state.params, *inputs)[0]
    assert np.array_equal(logits, state.apply_fn(restored.params, *inputs)[0])
    metrics = dict(
        kind=args.kind,
        balanced=args.balanced,
        subgoal_period=args.subgoal_period,
        epochs=args.epochs,
        updates=int(state.step),
        seconds=time.monotonic() - started,
        reload_equal=True,
        first64_accuracy=float(
            np.mean(np.asarray(logits.argmax(-1)) == d["action"][:64])
        ),
    )
    (out / "train.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["cnn", "gru", "expert"], default="cnn")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--out", required=True)
    p.add_argument("--subgoal-period", choices=[1, 4], default=1, type=int)
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--resume", action="store_true")
    fit(p.parse_args())
