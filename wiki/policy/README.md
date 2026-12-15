# Policy

**Next design** · [One policy for Lift, Stack and Sort](multitask.md) covers the two input streams, calibration randomization and weighted action loss. The sections below describe existing checkpoints.

Lift and Stack have separate checkpoints selected by the console prompt. Both use the same [observation processing](../../src/so101/policy/observation.py) and [command adapter](../../src/so101/actuator/targets.py). The actor receives the front and right wrist images plus measured right-arm joints. Simulator geometry, phase annotations, pickup flags and the seed stay outside the actor.

## BC study actors (checkpoint v3)

[Architecture diagrams and action equations](../training/bc-study.md#policy-boundary) describe the deterministic chunk and reduced ACT variants. The training defaults preserve the original chunk settings. The [study launcher](../../scripts/run_bc_study.py) explicitly selects command history, action representation and execution per experiment. V3 stores the architecture, observation specification, normalization, target limits, horizon, execution defaults and actor weights. ACT consumes only current observations at inference and fixes the style vector to zero. The exported actor excludes the posterior and auxiliary heads.

`InferencePolicy` reconstructs absolute plans before queueing or averaging overlapping proposals for a single physical timestep. The shared adapter limits each command against the actual last issued target. Evaluator overrides leave checkpoints unchanged. The original `chunk.previous_command=true` flag remains a compatibility alias for full conditioning.

## Action chunks (checkpoint v2)

The default [ChunkActor](../../src/so101/policy/actor.py) is a deterministic transformer decoder with learned future-action queries. It borrows the action-chunk idea from ACT and uses no latent variable, variational objective or temporal ensemble.

1. Take frames at steps t−5 and t, padding early history with the first observation. Resize each RGB view to 192 × 144 and use ImageNet normalization with the pretrained encoder. Apply independent per-camera brightness and contrast jitter consistently across both times during training.
2. Share a fine-tuned ResNet-18 across the four images. Preserve the final 5 × 6 spatial grid per image, project to 192 channels and add learned positions that distinguish camera, time and location. Append one token for the two six-joint measurements. The default omits the previous command from the network to reduce the incentive to copy it. The adapter still tracks every issued target.
3. Three decoder layers with six attention heads and dropout 0.1 produce 30 normalized absolute six-joint targets through a tanh output. Only real future steps contribute to the masked L1 loss. Windows stop at episode boundaries. See [training](../training/bc-study.md#data-and-optimization).
4. Execute the first five proposals, then predict again from updated history. Each call consumes a fresh observation and returns a single bounded, slew-limited vector. At 30 Hz this replans about every 167 ms. A slip can go uncorrected between plans. Compare `chunk.execute=1` on development seeds if timing permits. Reset clears the queue, image history and previous command.

[Settings](../../configs/training.yaml) and weights travel in `best.pt`. The evaluator loads them without downloading pretrained weights. Use [the runbook](../training/runbook.md) for staging and evaluation.

## Single-command baseline (checkpoint v1)

`bc.architecture=single` selects the adjacent-frame, pooled ResNet-18 and squashed Gaussian head. It includes the previous issued target, learns per-joint scales by negative log-likelihood and uses the squashed location at inference.

## Residual actors (checkpoints v3 and v4)

The [residual head](../../src/so101/policy/actor.py) takes the first decoder token and joint features from a frozen chunk actor. A 128-unit hidden layer predicts one six-joint correction shared by the whole plan. The output layer starts at zero. The correction is scaled in joint slew units after the base plan is decoded. The adapter still limits every issued command.

Version 3 stores the residual head alongside the base. Version 4 adds fixed feature means and scales from the initial rollout. The standardizer clamps normalized features to ±5. Loading restores these buffers, so evaluation needs no calibration data. The [streamed Lift trainer](../../scripts/lift_dagger/aggregate.py) uses a plain A1 actor.
