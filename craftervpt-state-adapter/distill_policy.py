"""Fine-tune the state adapter on teacher-forced Craftax episodes."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from crafterdojo.model.vpt.lib.tree_util import tree_map
from torch.nn import functional as F

from pipeline import (
    ACTION_COUNT, DTYPE, POLICY_SCHEMA, ROW_SIZE, SCHEMA, STATE_SIZE, WEIGHTS,
    load_state_policy, positive, split_episodes,
)


def run_epoch(policy, adapter, episodes, chunk_size, embedding_weight, optimizer=None):
    kl_total = mse_total = matches = frames = 0
    # Validation uses the same recurrent path with no gradient recording.
    with torch.set_grad_enabled(optimizer is not None):
        for rows in episodes:
            memory = policy.initial_state(1)
            for start in range(0, len(rows), chunk_size):
                chunk = torch.from_numpy(rows[start:start + chunk_size].astype(np.float32))[None]
                features = chunk[..., :STATE_SIZE]
                embedding_target = chunk[..., STATE_SIZE:ROW_SIZE]
                teacher_logp = F.log_softmax(chunk[..., ROW_SIZE:], dim=-1)
                first = torch.zeros(features.shape[:2], dtype=torch.bool)
                first[:, 0] = start == 0

                # The identity image modules pass this embedding to Tiny's recurrence.
                embedding = adapter(features)
                (student_logp, _, _), memory = policy({"img": embedding}, first, memory)
                memory = tree_map(lambda tensor: tensor.detach(), memory)
                student_logp = student_logp.reshape_as(teacher_logp)

                kl = F.kl_div(student_logp, teacher_logp, log_target=True, reduction="none")
                kl = kl.sum(dim=-1).mean()
                mse = F.mse_loss(embedding, embedding_target)
                loss = kl + embedding_weight * mse
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite distillation loss")
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        adapter.parameters(), 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()

                count = features.shape[1]
                kl_total += kl.item() * count
                mse_total += mse.item() * count
                matches += (student_logp.argmax(-1) == teacher_logp.argmax(-1)).sum().item()
                frames += count

    return {
        "kl": kl_total / frames,
        "mse": mse_total / frames,
        "agreement": matches / frames,
    }


def describe(metrics):
    return (f"KL {metrics['kl']:.5f} | embedding MSE {metrics['mse']:.5f} | "
            f"top-1 agreement {metrics['agreement']:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("initial_adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--threads", type=positive, default=2)
    parser.add_argument("--chunk-size", type=positive, default=64)
    parser.add_argument("--epochs", type=positive, default=20)
    parser.add_argument("--patience", type=positive, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embedding-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not np.isfinite(args.embedding_weight) or args.embedding_weight < 0:
        parser.error("--embedding-weight must be finite and nonnegative")
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.data / "schema.txt").read_text() != POLICY_SCHEMA:
        raise ValueError("Use data collected with --policy-targets --stride 1")
    teacher = sha256(args.weights.read_bytes()).hexdigest()
    if teacher != (args.data / "teacher.sha256").read_text():
        raise ValueError("Rollout data was created by a different teacher")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    training_paths, validation_paths = split_episodes(args.data, args.seed)
    training, validation = (
        [np.memmap(path, mode="r", dtype=DTYPE).reshape(-1, ROW_SIZE + ACTION_COUNT)
         for path in paths]
        for paths in (training_paths, validation_paths)
    )
    policy = load_state_policy(args.initial_adapter, args.weights)
    adapter = policy.net.img_process.requires_grad_(True)
    policy.net.img_process = torch.nn.Identity()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)

    def save(epoch, metrics):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temporary:
            checkpoint = Path(temporary) / "adapter.pt"
            torch.save({
                "adapter": adapter.state_dict(),
                "width": adapter[0].out_features,
                "schema": SCHEMA,
                "teacher": teacher,
                "epoch": epoch,
                "validation_kl": metrics["kl"],
                "validation_mse": metrics["mse"],
                "validation_agreement": metrics["agreement"],
            }, checkpoint)
            checkpoint.replace(args.output)

    baseline = run_epoch(policy, adapter, validation, args.chunk_size, args.embedding_weight)
    print(f"Initial validation | {describe(baseline)}", flush=True)
    best_kl, best_epoch = baseline["kl"], 0
    save(best_epoch, baseline)
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(training)
        train_metrics = run_epoch(
            policy, adapter, training, args.chunk_size, args.embedding_weight, optimizer
        )
        validation_metrics = run_epoch(policy, adapter, validation, args.chunk_size, args.embedding_weight)
        print(f"Epoch {epoch:2d} train | {describe(train_metrics)}", flush=True)
        print(f"Epoch {epoch:2d} val   | {describe(validation_metrics)}", flush=True)
        if validation_metrics["kl"] < best_kl:
            best_kl, best_epoch = validation_metrics["kl"], epoch
            save(epoch, validation_metrics)
        elif epoch - best_epoch >= args.patience:
            break
    print(f"Best validation KL {best_kl:.5f} at epoch {best_epoch} | "
          f"{perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
