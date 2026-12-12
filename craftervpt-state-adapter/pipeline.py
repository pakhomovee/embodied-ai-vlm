"""Distill CrafterVPT-tiny's visual input projection from Craftax state."""

import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import torch
from craftax.craftax_classic.constants import OBS_DIM
from craftax.craftax_env import make_craftax_env_from_name
from crafterdojo.agent.vpt.crafter_rl_agent import CrafterRLAgent
from crafterdojo.common.checkpoint import load_state_dict
from crafterdojo.env.craftax import AGENT_RESOLUTION, RENDER_CELL_SIZE, _render_state, render_craftax_pixels
from crafterdojo.env.craftax import _render_state as render_state
from crafterdojo.model.vpt.config import load_model_parameters
from crafterdojo.model.vpt.lib.tree_util import tree_map
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

WEIGHTS = (
    Path(__file__).resolve().parent.parent
    / "crafterdojo/upstream/models/vpt/tiny.safetensors"
)
STATE_SIZE = 1345 + 3 * 4
HIDDEN_SIZE = 128
ACTION_COUNT = 17
ROW_SIZE = STATE_SIZE + HIDDEN_SIZE
DTYPE = np.dtype("<f2")
SCHEMA = "classic-symbolic-visible-arrows-v1"
POLICY_SCHEMA = SCHEMA + "+teacher-logp-v1"


def load_tiny(weights):
    net, head, lora = load_model_parameters(weights.with_suffix(".yaml"))
    policy = CrafterRLAgent("cpu", net, head, lora).policy
    policy.load_state_dict(load_state_dict(weights), strict=True)
    return policy.eval().requires_grad_(False)


@jax.jit
def encode_state(symbolic, state):
    # The symbolic observation records arrow occupancy, but the sprites also
    # depend on arrow direction. Add masked local positions and orientations.
    offset = state.arrows.position - state.player_position
    half_view = jnp.array(OBS_DIM) // 2
    visible = state.arrows.mask & jnp.all(
        (offset >= -half_view) & (offset < jnp.array(OBS_DIM) - half_view), axis=1
    )
    arrows = jnp.concatenate((offset / half_view, state.arrow_directions), axis=1)
    arrows = jnp.where(visible[:, None], arrows, 0)
    return jnp.concatenate((symbolic, arrows.ravel())).astype(jnp.float32)


def make_adapter(width):
    return nn.Sequential(
        nn.Linear(STATE_SIZE, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, HIDDEN_SIZE),
        nn.ReLU(),
    )


def install_adapter(policy, adapter):
    """The first observation argument to policy.act is now {'img': features}."""
    policy.net.img_preprocess = nn.Identity()
    policy.net.img_process = adapter.eval()
    return policy


def load_state_policy(checkpoint, weights=WEIGHTS):
    """Load a trained policy. Use encode_state and policy.act with fresh episode memory."""
    weights = Path(weights)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA or saved["teacher"] != sha256(weights.read_bytes()).hexdigest():
        raise ValueError("Adapter schema or CrafterVPT-tiny checkpoint mismatch")
    adapter = make_adapter(saved["width"])
    adapter.load_state_dict(saved["adapter"], strict=True)
    return install_adapter(load_tiny(weights), adapter.requires_grad_(False))


def initial_memory(policy):
    device = next(policy.parameters()).device
    return tree_map(lambda value: value.to(device) if value is not None else None,
                    policy.initial_state(1))


class Collector:
    def __init__(self, policy, student=None):
        self.policy = policy
        self.student = student
        self.env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False)
        self.params = self.env.default_params

    @torch.no_grad()
    def gpu_episodes(self, seeds, steps, expired):
        """Generate one batch of independent episodes with GPU resident states."""
        if not hasattr(self, '_batch_step'):
            self._batch_split = jax.jit(jax.vmap(jax.random.split))
            self._batch_reset = jax.jit(jax.vmap(lambda key: self.env.reset(key, self.params)))
            self._batch_step = jax.jit(jax.vmap(
                lambda key, state, action: self.env.step(key, state, action, self.params)
            ))
            self._batch_observe = jax.jit(jax.vmap(
                lambda symbolic, state: (encode_state(symbolic, state),
                                         render_craftax_pixels(state, RENDER_CELL_SIZE))
            ))
        count = len(seeds)
        device = next(self.policy.parameters()).device
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds))
        split = self._batch_split(keys)
        keys = split[:, 0]
        symbolic, state = self._batch_reset(split[:, 1])
        memory = self.policy.initial_state(count)
        memory = tree_map(lambda x: x.to(device) if x is not None else None, memory)
        student_memory = None
        if self.student is not None:
            student_memory = tree_map(lambda x: x.to(device) if x is not None else None,
                                      self.student.initial_state(count))
        first = torch.ones(count, dtype=torch.bool, device=device)
        live = torch.ones_like(first)
        lengths = torch.zeros(count, dtype=torch.int32, device=device)
        replay = torch.empty((steps, count, ROW_SIZE + ACTION_COUNT), dtype=torch.float16, device=device)
        embedding = None

        def capture(_module, _inputs, output):
            nonlocal embedding
            embedding = output[:, 0]

        with self.policy.net.img_process.register_forward_hook(capture):
            for index in range(steps):
                if index % 16 == 0 and expired():
                    return None
                features, pixels = self._batch_observe(symbolic, state)
                features = torch.from_dlpack(features)
                images = torch.from_dlpack(pixels).to(torch.uint8)
                if images.shape[1:3] != AGENT_RESOLUTION[::-1]:
                    images = torch.nn.functional.interpolate(
                        images.permute(0, 3, 1, 2).float(), size=AGENT_RESOLUTION[::-1],
                        mode='bilinear', align_corners=False,
                    ).round().to(torch.uint8).permute(0, 2, 3, 1)
                action, memory, result = self.policy.act({'img': images}, first, memory, return_pd=True)
                if self.student is not None:
                    action, student_memory, _ = self.student.act({'img': features}, first, student_memory)
                replay[index, :, :STATE_SIZE] = features
                replay[index, :, STATE_SIZE:ROW_SIZE] = embedding
                replay[index, :, ROW_SIZE:] = result['pd'].reshape(count, ACTION_COUNT)
                lengths += live
                split = self._batch_split(keys)
                keys = split[:, 0]
                actions = jax.dlpack.from_dlpack(action.reshape(count).int().contiguous())
                symbolic, state, _, done, _ = self._batch_step(split[:, 1], state, actions)
                live &= ~torch.from_dlpack(done)
                if index == 0:
                    first.zero_()
                if index % 16 == 15 and not live.any().item():
                    break
        rows = replay[:index + 1].cpu().numpy()
        return [np.ascontiguousarray(rows[:length, column]) for column, length in enumerate(lengths.tolist())]

    @torch.no_grad()
    def episode(self, seed, steps, stride, policy_targets=False):
        key = jax.random.PRNGKey(seed)
        key, reset_key = jax.random.split(key)
        symbolic, state = self.env.reset(reset_key, self.params)
        memory = initial_memory(self.policy)
        student_memory = initial_memory(self.student) if self.student else None
        device = next(self.policy.parameters()).device
        embedding = None

        def capture(_module, _inputs, output):
            nonlocal embedding
            embedding = output[0, 0]

        with self.policy.net.img_process.register_forward_hook(capture):
            for index in range(steps):
                image = torch.from_numpy(_render_state(state))[None].to(device)
                first = torch.tensor([index == 0], device=device)
                action, memory, result = self.policy.act(
                    {"img": image}, first, memory, return_pd=policy_targets
                )
                if self.student is not None:
                    features = np.array(encode_state(symbolic, state))
                    action, student_memory, _ = self.student.act(
                        {"img": torch.from_numpy(features)[None].to(device)}, first, student_memory
                    )
                if index % stride == 0:
                    features = np.asarray(encode_state(symbolic, state))
                    fields = (features, embedding.cpu().numpy())
                    if policy_targets:
                        fields += (result["pd"].reshape(ACTION_COUNT).cpu().numpy(),)
                    yield np.concatenate(fields).astype(DTYPE)
                key, step_key = jax.random.split(key)
                symbolic, state, _, done, _ = self.env.step(
                    step_key, state, int(action.item()), self.params
                )
                if bool(done):
                    break


def collect(args):
    if args.student and (not args.policy_targets or args.stride != 1):
        raise ValueError("Student rollouts require --policy-targets --stride 1")
    if args.policy_targets and args.stride != 1:
        raise ValueError("Policy distillation requires contiguous episodes. Use --stride 1.")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    student = load_state_policy(args.student, args.weights) if args.student else None
    collector = Collector(load_tiny(args.weights), student)
    start = perf_counter()
    saved = 0
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        data = Path(temporary) / "data"
        data.mkdir()
        (data / "teacher.sha256").write_text(sha256(args.weights.read_bytes()).hexdigest())
        (data / "schema.txt").write_text(POLICY_SCHEMA if args.policy_targets else SCHEMA)
        for episode in range(args.episodes):
            with (data / f"episode_{episode:04d}.bin").open("wb") as stream:
                for row in collector.episode(
                    args.seed + episode, args.steps, args.stride, args.policy_targets
                ):
                    row.tofile(stream)
                    saved += 1
            print(f"Episode {episode + 1}/{args.episodes} | {saved:,} pairs so far", flush=True)
        data.rename(args.output)
    print(f"Saved {saved:,} pairs from {args.episodes} episodes in {perf_counter() - start:.1f}s")


class Episode:
    def __init__(self, path):
        self.rows = np.memmap(path, mode="r", dtype=DTYPE).reshape(-1, ROW_SIZE)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index].astype(np.float32)
        return row[:STATE_SIZE], row[STATE_SIZE:]


def split_episodes(path, seed):
    episodes = sorted(path.glob("episode_*.bin"))
    if len(episodes) < 2:
        raise ValueError("Collect at least two episodes for an episode-level split")
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    validation_count = max(1, round(len(episodes) * 0.2))
    return episodes[validation_count:], episodes[:validation_count]


def data_loaders(path, batch, seed):
    training_paths, validation_paths = split_episodes(path, seed)
    validation = ConcatDataset([Episode(p) for p in validation_paths])
    training = ConcatDataset([Episode(p) for p in training_paths])
    return (
        DataLoader(training, batch_size=batch, shuffle=True,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(validation, batch_size=batch),
    )


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.data / "schema.txt").read_text() != SCHEMA:
        raise ValueError("State encoding mismatch")
    teacher = (args.data / "teacher.sha256").read_text()
    torch.manual_seed(args.seed)
    training, validation = data_loaders(args.data, args.batch, args.seed)
    adapter = make_adapter(args.width)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    best = float("inf")
    best_epoch = 0
    stopping_reference = float("inf")
    last_improvement = 0
    print(f"{len(training.dataset):,} training pairs | {len(validation.dataset):,} validation pairs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        adapter.train()
        for features, target in training:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.mse_loss(adapter(features), target).backward()
            optimizer.step()
        adapter.eval()
        with torch.no_grad():
            squared_error = sum(
                nn.functional.mse_loss(adapter(features), target, reduction="sum").item()
                for features, target in validation
            )
        mse = squared_error / (len(validation.dataset) * HIDDEN_SIZE)
        if not np.isfinite(mse):
            raise RuntimeError(f"Non-finite validation MSE at epoch {epoch}")
        print(f"Epoch {epoch:2d} | validation MSE {mse:.6f}", flush=True)
        if mse < best:
            best = mse
            best_epoch = epoch
            with TemporaryDirectory(dir=args.output.parent) as temporary:
                checkpoint = Path(temporary) / "adapter.pt"
                torch.save(dict(adapter=adapter.state_dict(), width=args.width, schema=SCHEMA,
                                teacher=teacher, epoch=epoch, validation_mse=mse), checkpoint)
                checkpoint.replace(args.output)
        if mse < stopping_reference - args.min_delta:
            stopping_reference = mse
            last_improvement = epoch
        if args.patience and epoch - last_improvement >= args.patience:
            print(f"Validation plateaued after {epoch} epochs")
            break
    print(f"Best checkpoint at epoch {best_epoch} | validation MSE {best:.6f}")


def check(args):
    torch.manual_seed(0)
    collector = Collector(load_tiny(args.weights))
    started = perf_counter()
    with closing(collector.episode(0, args.steps + 1, 1)) as rollout:
        next(rollout)
        # The first environment step compiles when advancing the generator.
        next(rollout)
        warmup = perf_counter() - started
        started = perf_counter()
        count = 0
        for row in rollout:
            assert row.shape == (ROW_SIZE,) and np.isfinite(row).all()
            count += 1
        elapsed = perf_counter() - started
    if count == 0:
        raise RuntimeError("Rollout ended before the timing sample")
    print(f"Rollout warm-up {warmup:.1f}s | steady state {count / elapsed:.1f} frames/s")

    # Verify disk layout, episode holdout and the state-only policy path.
    with TemporaryDirectory() as directory:
        path = Path(directory)
        for episode in range(2):
            row.tofile(path / f"episode_{episode:04d}.bin")
        training, validation = data_loaders(path, 1, 0)
        features, target = next(iter(validation))
        assert len(training.dataset) == 1 and target.shape == (1, HIDDEN_SIZE)
        adapter = make_adapter(args.width)
        policy = install_adapter(collector.policy, adapter)
        action, _, output = policy.act(
            {"img": features}, torch.tensor([True]), policy.initial_state(1)
        )
        assert 0 <= action.item() < 17 and torch.isfinite(output["vpred"]).all()
    print("State-only VPT action and value verified")

    # Time the MLP and its gradients on synthetic input with no optimizer or updates.
    features = torch.randn(args.batch, STATE_SIZE)
    target = torch.rand(args.batch, HIDDEN_SIZE)
    loss = nn.MSELoss()
    parameters = tuple(adapter.parameters())
    for _ in range(3):
        torch.autograd.grad(loss(adapter(features), target), parameters)
    started = perf_counter()
    for _ in range(50):
        torch.autograd.grad(loss(adapter(features), target), parameters)
    print(f"MLP forward + gradients {(perf_counter() - started) / 50 * 1000:.2f} ms/batch")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=positive, default=2)
    commands = parser.add_subparsers(dest="command", required=True)

    probe = commands.add_parser("check")
    probe.add_argument("--weights", type=Path, default=WEIGHTS)
    probe.add_argument("--steps", type=positive, default=128)
    probe.add_argument("--batch", type=positive, default=256)
    probe.add_argument("--width", type=positive, default=256)
    probe.set_defaults(run=check)

    rollout = commands.add_parser("collect")
    rollout.add_argument("output", type=Path)
    rollout.add_argument("--weights", type=Path, default=WEIGHTS)
    rollout.add_argument("--episodes", type=positive, default=12)
    rollout.add_argument("--steps", type=positive, default=2048)
    rollout.add_argument("--stride", type=positive, default=4)
    rollout.add_argument("--policy-targets", action="store_true",
                         help="Cache teacher action log probabilities for contiguous training")
    rollout.add_argument("--student", type=Path, help="Use this adapter to drive the rollout")
    rollout.add_argument("--seed", type=int, default=0)
    rollout.set_defaults(run=collect)

    fit = commands.add_parser("train")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--epochs", type=positive, default=20)
    fit.add_argument("--patience", type=positive, help="Stop after this many epochs without improvement")
    fit.add_argument("--min-delta", type=float, default=1e-5, help="Minimum MSE improvement for patience")
    fit.add_argument("--batch", type=positive, default=256)
    fit.add_argument("--width", type=positive, default=256)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--seed", type=int, default=0)
    fit.set_defaults(run=train)

    args = parser.parse_args()
    if args.command == "train" and (not np.isfinite(args.min_delta) or args.min_delta < 0):
        parser.error("--min-delta must be finite and nonnegative")
    torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
