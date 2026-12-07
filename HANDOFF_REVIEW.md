# GRPO handoff review

Source: `craftax-rl` at `155c308`. Working branch: `codex/grpo-training`.

## Correctness fixes prepared

- Rollout groups are published to `ready/` only after every atomically written `rollout.pt` exists and is nonempty. The wait has one shared deadline; missing records put the group in `failed/` with an explicit reason. Previously the loop timed out per episode and still advertised the group.
- An entirely filtered/stale batch does not run AdamW or advance the weight version. The old path could apply weight decay without any sampled training signal.
- An episode OOM aborts the distributed update. `Trainer.episode()` accumulates gradients chunk by chunk into master parameters, so skipping a failed episode could include its partial gradients with the full batch denominator. This change fails closed; it does not solve memory pressure or automatic queue recovery.

## Measurements needed before changing the algorithm

The checked-in configuration uses 8 groups per update, each containing 8 episodes: 64 games, not 8. The README estimates roughly 7.8 million processed tokens per update. Separate rollout time, training time, synchronization and weight publication before interpreting minutes per update as an engine defect.

Discounted per-action returns can change credit assignment but do not inherently reduce tokens processed. Compare them as a separate experiment, with explicit return normalization and one advantage per sampled assistant turn. Forced/template tokens must retain zero loss. Equal total episode returns do not imply equal per-turn returns, so the existing group filter cannot be copied unchanged into that experiment.

Repetition detection should first log candidates against saved episodes. Repeated actions can be useful gameplay; repeated wording alone is not evidence of failure. Any early-stop experiment must record the stop reason, retain the final sampled turn and its penalty, and report truncations separately from environment deaths. Do not silently mix a changed objective into an existing run/checkpoint.

## Validation and deployment state

`python3 -m unittest discover -s tests -v`: 3 record-publication tests passed.
`python3 -m compileall -q craftax_rl` and `git diff --check`: passed.

GPU/distributed execution has not been validated on this machine. SSH to the supplied server timed out before authentication. The route goes through Mullvad (Vienna relay at the time checked). No remote jobs or server files have been changed, and the live run has not been inspected. Resolve connectivity, inspect current processes/checkpoints, then run GPU checks before deploying or restarting training.
