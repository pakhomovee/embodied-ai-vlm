> **Latest completed work, remaining work, results and server commands: [TEAM_HANDOFF.md](TEAM_HANDOFF.md).** Deployment statements below may be historical.

# Team handoff: running the RL alternatives

Updated 2026-12-08. Branch: **`codex/grpo-training`**. Implementation commit: `37f7711`; use the latest branch for this guide.

**Current deployment:** see [SERVER_RUN.md](SERVER_RUN.md). The replacement server passed all 26 tests and the two-block VLM GPU smoke test. Continuous episode replays are integrated. Learning quality and full-run throughput still need measurement. Earlier SSH/staging limitations in the historical trace no longer describe the current deployment.

## 1. Get an isolated checkout

On the GPU server, use a new directory (the old `/data/craftax-rl` deployment may not be a Git checkout):

```sh
git clone --branch codex/grpo-training --single-branch https://github.com/pakhomovee/embodied-ai-vlm.git /data/craftax-rl-handoff
cd /data/craftax-rl-handoff
git rev-parse HEAD
/data/envs/rl/bin/python -m unittest discover -s tests -v
nvidia-smi
tmux ls
```

For an existing isolated checkout, use `git pull --ff-only` after checking for local edits. All terminals below must use the same checkout and filesystem. Commands assume the existing server environments and model at `/data/models/Qwen3.5-0.8B`; this is not a clean-machine dependency installer. Environment details are in README section 2.

Choose **one** option below. Examples assume GPUs 0 and 1 and port 8102 are available. Change them to your allocation. Do not attach a new trainer to the live baseline engine. Keep the baseline running until its owner coordinates a checkpointed stop if GPUs are needed. Use separate terminal/tmux sessions with unique names.

## 2. Choose the algorithm

| Option | Trainer | Collector | Update boundary | Default policy context |
|---|---|---|---|---|
| Original episode GRPO | `craftax_rl.train --credit episode` | `craftax_rl.rollout` | Completed groups of episodes | Long history |
| Turn reward-to-go | `craftax_rl.train --credit turn` | `craftax_rl.rollout` | Completed groups of episodes | Long history |
| Short-block A2C + GAE | `craftax_rl.block_train` | Started automatically by trainer | Fixed number of turns; games continue | Current frame + previous-action feedback |

The scheduling improvement is automatic in `craftax_rl.rollout`; no enable flag is needed. It does not apply to the separate synchronous block collector. Per-turn credit alone does not shorten collection. Only the block option removes the wait for full episodes.

## 3. Short-block A2C: two-block GPU smoke test

Terminal A — fresh, private engine:

```sh
cd /data/craftax-rl-handoff
CUDA_VISIBLE_DEVICES=0 TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.engine_server --port 8102 --max-games 8
```

Terminal B — wait until the engine responds, then run:

```sh
cd /data/craftax-rl-handoff
curl --fail http://127.0.0.1:8102/v1/stats
TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.block_train \
  --directory runs/block-a2c-smoke \
  --endpoint http://127.0.0.1:8102/v1 \
  --device cuda:1 --envs 2 --horizon 2 --updates 2 --keep-records
```

The trainer publishes its initial weights before collection. It requires a fresh engine (version 0, no sessions or queued requests) and a new run directory. It launches the harness collector itself: do **not** also launch `craftax_rl.rollout`.

Acceptance checks:

- Trainer exits successfully after two updates; `runs/block-a2c-smoke/metrics.jsonl` has two rows, versions 1 and 2, and four transitions per row.
- Value loss and gradient norms are finite; no stale-version, missing-record, CUDA or OOM errors.
- `checkpoint.pt` exists. With `--keep-records`, inspect `ready-000000.json` and `ready-000001.json`: `episode_step` continues across blocks unless the environment ended. An update is allowed with `completed_episodes: 0`.
- Record measured collection and update seconds. No fixed runtime or improvement is promised by the CPU tests.

After passing, restart only this private engine fresh and use a new directory, e.g. `runs/block-a2c-001`, with `--envs 8 --horizon 16 --updates 100`. This gives 128 transitions per update. Other defaults: `--gamma .99`, `--gae-lambda .95`, `--actor-lr 1e-6`, `--critic-lr 3e-4`, `--chunk-tokens 8192`, `--collection-timeout 3600` seconds. Use `--harness-python` to change the collector interpreter. See [design details](BLOCK_RL.md).

## 4. Episode GRPO or turn-credit training

Start the same fresh private engine as above. Use separate trainer and collector terminals. The following is a small wiring test: two groups × two games × at most two steps. It is **not** a learning benchmark and may produce zero learning signal.

Terminal B — turn-credit trainer:

```sh
cd /data/craftax-rl-handoff
TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.train \
  --run turn-smoke --credit turn --gamma 1 --max-staleness 0 \
  --gpus 1 --endpoints http://127.0.0.1:8102/v1 \
  --groups-per-step 2 --chunk-tokens 8192 --save-every 1 \
  --checkpoints checkpoints --weights-dir /dev/shm/craftax_rl --port 29521
```

Wait until `runs/turn-smoke/objective.json` exists and check that the trainer has no startup error. Then terminal C:

```sh
cd /data/craftax-rl-handoff
/data/envs/harness/bin/python -m craftax_rl.rollout \
  --run turn-smoke --endpoints http://127.0.0.1:8102/v1 \
  --group-size 2 --games-per-engine 8 --max-ready 2 --max-steps 2 \
  --invalid-loop-limit 0
```

These processes run continuously; unlike `block_train --updates 2`, they do not stop after two updates. If all advantages are zero, the trainer deliberately skips the optimizer update. For actual training, use a new run, remove `--max-steps`, and choose the group/batch sizes; defaults are group size 8 and 8 groups per update. Turn mode rejects any stale or mixed-version record, which can discard asynchronous work.

For original episode GRPO, use a different fresh run name in **both** commands and replace the trainer flags with `--credit episode --max-staleness 4`. Do not change credit mode or gamma within an existing run: `objective.json` rejects that change. Start the trainer first to initialize that file.

## 5. Optional invalid-reply cutoff: exactly where to set it

This option belongs to the **episode collector command**, `python -m craftax_rl.rollout`:

| Setting | Effect |
|---|---|
| Omit the flag, or `--invalid-loop-limit 0` | Disabled (default) |
| `--invalid-loop-limit 8` | End after eight consecutive identical invalid replies |
| Any integer ≥ 2 | Use that many consecutive identical invalid replies |

Replace `--invalid-loop-limit 0` in terminal C above with `--invalid-loop-limit 8` to enable it. Whitespace is normalized when comparing replies. A valid reply resets the counter; a different invalid reply starts a new sequence. Empty invalid replies count. Valid repeated `DO` actions never trigger it. It adds no new reward penalty, but does change episode termination and therefore future returns.

It is **not** a trainer flag, not a global setting, and is **not supported by `block_train`, `block_rollout`, or `play`**. It does not stop repetition within a single thinking response. Restarting a collector is required to change its command-line flags; for a clean comparison use a separate fresh run rather than mixing cutoff settings. Enabling it does not retroactively affect existing episodes or running processes.

The old `scripts/launch_rl.sh` forwards this via `ROLLOUT_ARGS="--invalid-loop-limit 8"`, but it hardcodes `/data/craftax-rl`, fixed tmux names and ports. It also does not enforce the trainer-first initialization required above. **Use the manual commands in this guide for the new isolated checkout**, rather than that legacy launcher.

## 6. Outputs, stopping, and remaining work

| Item | Episode / turn-credit | Block A2C |
|---|---|---|
| Metrics | `runs/<run>/metrics.jsonl` | `<directory>/metrics.jsonl` |
| Checkpoint | `checkpoints/<run>/latest.pt` with commands above | `<directory>/checkpoint.pt` |
| Episode or transition records | `runs/<run>/g*-r*/` (subject to pruning) | `<directory>/block-*/` when `--keep-records` is set |
| Cutoff evidence | `meta.json`: `end_reason=invalid_reply_loop`, `invalid_loop_limit`; metrics: `invalid_loop_episodes` | Not implemented |
| Resume | Existing periodic-checkpoint recovery; inspect claimed groups before restarting (README recovery notes) | Fresh run required; `--init-checkpoint` restores learned parameters/optimizers, not game states |
| Viewer | Existing episode viewer format | Continuous `episode-*-lane-*` replays in the existing viewer; independent of block pruning |

Block training exits after `--updates`; it cleans up its collector but leaves the separately started engine running. Stop that private engine in its own terminal when finished. Interrupting a block run preserves the last checkpoint but cannot resume the exact live environments. Avoid stopping an episode trainer mid-update; checkpoint and claimed-group recovery are not transactional.

Next owner should run the GPU smoke test, then compare frozen checkpoints on held-out seeds with matching initial weights, context, rewards and stopping rules. Record success/achievements, invalid replies, collection/update time and GPU time. Block context differs from long-history GRPO, so that comparison changes more than the optimizer. Live/replayed games are available with `python -m craftax_rl.viewer --runs runs --port 8770`; select the block run and episode. Replay files are retained even without `--keep-records`. Interrupted collection marks saved episodes `collector_interrupted`; it does not restore their game states.

No dedicated block-policy evaluation CLI is provided yet; the existing `play` command uses its own history settings and is not a matched block-policy benchmark.

[Action trace and CPU verification](RL_VERIFICATION.md) · [Block algorithm details](BLOCK_RL.md)
