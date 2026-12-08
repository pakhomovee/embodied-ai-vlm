> **Latest completed work, remaining work, results and server commands: [TEAM_HANDOFF.md](TEAM_HANDOFF.md).** Deployment statements below may be historical.

# GRPO handoff review

Source: `craftax-rl` at `155c308`. Working branch: `codex/grpo-training`.

## Fixes prepared

- Rollout admission now reserves individual games, releasing each slot when its episode finishes. A straggler no longer holds the slots of already finished games; complete groups and ready-queue backpressure are retained.
- Rollout groups are published to `ready/` only after every atomically written `rollout.pt` exists and is nonempty. The wait has one shared deadline; missing records put the group in `failed/` with an explicit reason. Previously the loop timed out per episode and still advertised the group.
- An entirely filtered/stale batch does not run AdamW or advance the weight version. The old path could apply weight decay without any sampled training signal.
- An episode OOM aborts the distributed update. `Trainer.episode()` accumulates gradients chunk by chunk into master parameters, so skipping a failed episode could include its partial gradients with the full batch denominator. This change fails closed; it does not solve memory pressure or automatic queue recovery.

## Measurements needed before changing the algorithm

The checked-in configuration uses 8 groups per update, each containing 8 episodes: 64 games, not 8. The README estimates roughly 7.8 million processed tokens per update. Separate rollout time, training time, synchronization and weight publication before interpreting minutes per update as an engine defect.

Discounted per-action returns can change credit assignment but do not inherently reduce tokens processed. Compare them as a separate experiment, with explicit return normalization and one advantage per sampled assistant turn. Forced/template tokens must retain zero loss. Equal total episode returns do not imply equal per-turn returns, so the existing group filter cannot be copied unchanged into that experiment.

Repetition detection should first log candidates against saved episodes. Repeated actions can be useful gameplay; repeated wording alone is not evidence of failure. Any early-stop experiment must record the stop reason, retain the final sampled turn and its penalty, and report truncations separately from environment deaths. Do not silently mix a changed objective into an existing run/checkpoint.

## Validation and deployment state

`python3 -m unittest discover -s tests -v`: 7 record-publication and scheduling tests passed.
`python3 -m compileall -q craftax_rl` and `git diff --check`: passed.

GPU/distributed execution of these changes has not been validated. No live jobs or server files have been modified.

## Live inspection after switching VPN relays (December 8)

SSH succeeded after changing Mullvad relays. The server's deployed `/data/craftax-rl` is a plain directory, not a Git checkout; do not use a blind `git pull` or overwrite it without comparing files.

Run `rl-001` has completed seven updates / 448 episodes. Its engine, trainer, rollout manager and viewer tmux sessions are alive. All completed metric rows report zero skipped OOMs. Latest mean achievements: 0.50 per episode (earlier rows: 0.328, 0.375, 0.531, 0.641, 0.594, 0.594). These changing training samples are not a held-out learning test.

Recent updates 5–7 took 1,356 / 2,053 / 1,718 seconds end-to-end; actual training took 927 / 1,066 / 836 seconds. Both rollout availability and training contribute to latency. Seven ready groups were queued at inspection while the trainer requires eight, and the engine had only 15 active sessions despite capacity 48. The rollout manager reserves capacity by active group count, so finished games inside unfinished groups do not free group slots; examine this scheduling bottleneck before optimizing GPU kernels.

The existing viewer is reachable through a localhost-only SSH tunnel at http://127.0.0.1:8770/ (HTTP 200 verified). The tunnel depends on this local SSH process and VPN connection remaining alive.
