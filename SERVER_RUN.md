> **Latest completed work, remaining work, results and server commands: [TEAM_HANDOFF.md](TEAM_HANDOFF.md).** Deployment statements below may be historical.

# Replacement server: block A2C run (2026-12-08)

## Current run and GUI/output fixes

The active run is now **`block-a2c-002`**, from `/data/craftax-a2c-v2`, runtime commit **`fee09eb`**. The older `block-a2c-001` trainer was stopped and its checkpoint preserved. Actor, critic and optimizer state were restored at version 35 into fresh games (seed 1000). Old replays remain accessible.

Changes verified with 28 Python tests on laptop and server, plus a JavaScript test of the production Play handler:

- Play at the newest step restarts replay from the beginning and leaves Live mode.
- The viewer labels collecting versus training-update pauses; active turns stream thinking/reply progress.
- Polling has timeouts, retry feedback, overlapping-request protection and protection against stale episode responses.
- The block policy now has a 96-token reply budget, an explicit single-object instruction, and engine-side stopping at the first complete legal action. Injected closing tokens remain excluded from the RL loss; no arbitrary replacement action is invented.
- `--init-checkpoint` restores actor/critic/optimizers into a fresh run, not exact live environments. Creating a `STOP` file in the new run directory requests a stop after the next completed checkpoint/publication.

First updated block: 62/64 valid actions; 78.55 seconds total. Across the first 256 actions, 252 were valid (98.4%), 252 ended with `action_complete`, four malformed/empty replies ended with `stop`, and none hit the reply cap. This is an observed output-format improvement, not a matched-seed gameplay evaluation or a guarantee of perfect actions.

Current command (already running; do not duplicate):

```sh
cd /data/craftax-a2c-v2
TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.block_train \
  --directory /data/craftax-a2c/runs/block-a2c-002 \
  --endpoint http://127.0.0.1:8102/v1 --device cuda:1 \
  --envs 8 --horizon 8 --updates 100 --seed 1000 --reply-tokens 96 \
  --init-checkpoint /data/craftax-a2c/runs/block-a2c-001/checkpoint.pt
```

Logs: `/data/logs/a2c-v2-train.log`, `a2c-v2-engine.log`, `a2c-v2-viewer.log`. Metrics/checkpoints/replays: `/data/craftax-a2c/runs/block-a2c-002/`. Tmux names and viewer port remain the same. Refresh the browser and select `block-a2c-002`.

## Earlier deployment record

Server: `ubuntu@36.103.203.88`. Checkout: `/data/craftax-a2c`, branch `codex/grpo-training`, runtime code commit `75c3862`.

The server reboot had already stopped the old GRPO processes: no tmux sessions or Craftax processes were running and all GPUs were idle. Its checkpoint remains untouched at `/data/craftax-rl/checkpoints/rl-001/latest.pt` (9.6 GB, update 20). The new deployment is separate.

## Verification completed

- All 26 tests passed locally and on the replacement server, including viewer HTTP endpoints and replay continuity across training blocks.
- A real two-block GPU smoke test (`block-a2c-smoke`, 2 games × 2 turns) completed successfully with exit code 0, finite critic loss and actor gradient norm, two weight publications and a saved actor/critic checkpoint.
- First block: 40.83 s collection + 188.73 s update (includes initial kernel compilation).
- Second block: 13.15 s collection + 59.45 s update.
- These four-transition smoke timings do not establish a speedup for the 64-transition training configuration or improved game performance. The logged gradient norm is before clipping; the trainer clips at 1.0.

## Observed first training update

`block-a2c-001` successfully completed its first full-size update: **64 transitions in 113.26 s** (57.07 s collection, 56.18 s update/checkpoint/publication). Critic loss was finite (3.865); no episode had ended yet. The engine then collected the next block at weight version 1. The viewer API showed all eight continuing episodes at 16 steps each, confirming replay continuity while training blocks are pruned.

Invalid-action fraction in that first block was 0.3594. This is a diagnostic, not evidence of improvement. An update contains far fewer transitions than the old 64-complete-episode GRPO batch; do not describe the timing ratio as equal-work throughput or learning speedup.

## Training configuration

Run: `block-a2c-001`; 8 games × 8 turns = 64 transitions/update, 100 updates requested, fresh base model, actor GPU 1 and engine GPU 0. The collector is started by the trainer. Every update saves actor and critic state. This run learns from the environment, without expert actions or demonstrations.

```sh
cd /data/craftax-a2c
TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.block_train \
  --directory runs/block-a2c-001 --endpoint http://127.0.0.1:8102/v1 \
  --device cuda:1 --envs 8 --horizon 8 --updates 100
```

The command is already launched in tmux; do not launch a duplicate. Sessions:

- `a2c-engine`: engine on port 8102, GPU 0.
- `a2c-train`: trainer and its collector, GPU 1.
- `a2c-viewer`: replay viewer on server localhost port 8770.

SSH and inspect:

```sh
ssh ubuntu@36.103.203.88
tmux ls
tail -20 /data/logs/a2c-train.log
tail -2 /data/craftax-a2c/runs/block-a2c-001/metrics.jsonl
```

Exit status, once training exits: `/data/logs/a2c-train.exit`. Logs also include `a2c-engine.log`, `a2c-viewer.log`, `a2c-smoke.log` under `/data/logs`. Normal SSH/internet disconnection does not stop tmux jobs. Process/server restarts still cannot restore exact live-game states.

## Watch and replay

On your laptop, keep this tunnel running (use a free local port if 8771 is occupied):

```sh
ssh -N -L 127.0.0.1:8771:127.0.0.1:8770 ubuntu@36.103.203.88
```

Open http://127.0.0.1:8771/ and select `block-a2c-001`. Select an episode, disable Live to scrub older steps, and press Play to replay recorded actions. Play is playback, not a command to run the model. New steps appear after each action completes; there is no in-progress token stream in this collector's viewer.

Each lane writes continuous `episode-*-lane-*/` records with PNG frames, actions, thinking, feedback and rewards. They persist across update boundaries and remain after disposable training blocks are pruned. Training metrics include block collection/update time, critic loss and invalid-action rate. Completed-game return is blank until a game actually finishes.

The smoke run remains available for comparison/replay. Neither the smoke nor launching the training run establishes that the policy is good at the game; that requires measured learning and held-out evaluation.
