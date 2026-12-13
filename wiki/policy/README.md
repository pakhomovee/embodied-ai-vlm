# Policy

Lift and Stack have separate checkpoints selected by the console prompt. Both use the same [observation processing](../../src/so101/policy/observation.py) and [command adapter](../actuation/README.md). The actor receives the front and right wrist images plus measured right-arm joints. Simulator geometry, phase annotations, pickup flags and the seed stay outside the actor.

## Action chunks (checkpoint v2)

The default [ChunkActor](../../src/so101/policy/actor.py) is a deterministic transformer decoder with learned future-action queries. It borrows the action-chunk idea from ACT and uses no latent variable, variational objective or temporal ensemble.

1. Take frames at steps t−5 and t, padding early history with the first observation. Resize each RGB view to 192 × 144 and use ImageNet normalization with the pretrained encoder. Apply independent per-camera brightness and contrast jitter consistently across both times during training.
2. Share a fine-tuned ResNet-18 across the four images. Preserve the final 5 × 6 spatial grid per image, project to 192 channels and add learned positions that distinguish camera, time and location. Append one token for the two six-joint measurements. The default omits the previous command from the network to reduce the incentive to copy it. The adapter still tracks every issued target.
3. Three decoder layers with six attention heads and dropout 0.1 produce 30 normalized absolute six-joint targets through a tanh output. Only real future steps contribute to the masked L1 loss. Windows stop at episode boundaries. See [training](../training/README.md#3-prepare-the-demos-and-establish-a-bc-baseline).
4. Execute the first five proposals, then predict again from updated history. Each call consumes a fresh observation and returns a single bounded, slew-limited vector. At 30 Hz this replans about every 167 ms. A slip can go uncorrected between plans. Compare `chunk.execute=1` on development seeds if timing permits. Reset clears the queue, image history and previous command.

[Settings](../../configs/training.yaml) and weights travel in `best.pt`. The console loads them without downloading pretrained weights. Use [the runbook](../training/runbook.md) for staging and evaluation and [the console adapter](../adapters/README.md) for packaging.

## Single-command baseline (checkpoint v1)

`bc.architecture=single` selects the adjacent-frame, pooled ResNet-18 and squashed Gaussian head. It includes the previous issued target, learns per-joint scales by negative log-likelihood and uses the squashed location at inference. PPO fine-tunes v1 directly.

## Residual PPO (checkpoint v3)

The [trainer](../training/runbook.md#5-train-residual-ppo-on-lift) freezes v2 in evaluation mode. The residual head consumes the first decoded token and the same joint features as the base. Its zero-initialized final layer preserves the BC commands before learning. At inference the six outputs specify a correction in fractions of each joint's slew. The adapter adds this correction to each proposed absolute target before clipping and limiting it against the last command. All three versions load through the same evaluator and console entry points.
