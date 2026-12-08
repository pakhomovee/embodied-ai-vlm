# Team handoff — completed work and remaining work

Updated 2026-12-08. Branch: `codex/grpo-training`. Runtime before this handoff: `e326405`. This document supersedes deployment status in the older notes. The separate PPO project is on `codex/ppo-baseline` (`986a4cb`).

## 1. Completed work

### RL correctness and update latency

- Original GRPO now waits for every nonempty, atomically published rollout record; incomplete groups fail rather than silently train on partial data. Empty/filtered batches skip optimizer and version changes. An OOM aborts the whole distributed update instead of applying partial gradients.
- Rollout slots are reused when individual games finish, with group admission and queue backpressure. Slow games no longer unnecessarily occupy finished games' slots.
- Optional **turn credit** (`train --credit turn --gamma 1 --max-staleness 0`) uses reward-to-go and a leave-one-out peer baseline, checks every sampled token's version, and excludes prompt/injected tokens from loss. Objective settings are checked on resume. It still requires completed episodes.
- Added **short-block A2C + GAE**, a separate algorithm, not PPO. It updates after a fixed block, bootstraps nonterminal states with a learned image critic, and continues the same games across updates. True terminal states reset GAE. Actor and critic gradients are clipped; checkpoints contain both models and optimizers. Current configuration is 8 games × 8 turns = 64 transitions/update.
- The block trainer publishes initial weights before collection and validates rollout versions. Each action gets a fresh engine session to avoid carrying stale recurrent/cache state across weight updates.

### Actions, repetition diagnostics, and reasoning memory

- Shared parsing of the 17 legal actions, explicit single-JSON instructions, 96 reply tokens, and optional engine stopping on a complete legal action. Closing tokens inserted by the engine are masked from RL loss. Invalid replies remain visible as invalid NOOPs; the implementation does not substitute expert actions.
- Optional legacy rollout cutoff: `python -m craftax_rl.rollout ... --invalid-loop-limit 3`. Default `0` disables it; values at least 2 enable it. It stops identical consecutive invalid replies, normalizing whitespace. A valid reply resets the counter. This flag is **not** a block-trainer option and does not stop valid but unproductive DO actions or repetition within one thought.
- Block agents now receive their recent reasoning, answers, actions, outcomes, rewards, and achievements in `<recent_turns>`, alongside the current image. Defaults: `--history-turns 8 --history-chars 16000`; set turns to `0` for an ablation. History survives weight-update boundaries, clears on actual episode reset, and drops oldest entries to stay bounded. Earlier images are not retained.
- History is actually included in training prompts, with zero loss mask on historical tokens. Server records verified the previous thought survives the version 60→61 boundary and that history is masked correctly. This fixes missing context; it does not guarantee correct reasoning or successful exploration.

### Replay and GUI

- Block training writes persistent continuous episode folders, frames, actions, thoughts, feedback, rewards, versions, and history counts. Replays survive disposable training-block pruning.
- Live token progress and explicit collecting/updating/stopped status explain pauses during optimizer updates. Polling has timeouts, retries, overlapping-request protection, and stale-response checks.
- Play at the final frame restarts playback and leaves Live mode. Play replays saved actions; it does not instruct the model to act. Other episodes and earlier runs remain selectable.

### Evaluation and memory allocation

- `eval_memory` compares a frozen policy with memory off/on on matched world seeds.
- `eval_checkpoint` evaluates a fixed checkpoint with specified memory settings, writes `evaluation.json`, and retains viewer replays. It scores only each lane's first episode, avoiding extra reset episodes in the comparison.
- Metrics include native achievements, wood/stone pickaxe and sword success, native return, invalid-action fraction, survival, and repeated same-action/same-outcome runs without positive reward. The latter is a diagnostic proxy, not proof that an action is useless.
- Paired-seed bootstrap comparisons are implemented in `eval_memory.compare` (5,000 draws). Decoding remains stochastic; matching world seeds does not fix sampler randomness.
- `engine_server --kv-reserve-gb 12` reserves more temporary GPU memory for long-history prefills. Default remains 3 GiB. A 16-game memory evaluation OOMed with the smaller reserve; that incomplete result is excluded.

### Separate PPO baseline and training data

On `codex/ppo-baseline`, added dataset audit, PPO training, optional behavior-cloning initialization and reward shaping, four-task suite, Colab setup, replay/report/plot tools, artifact packaging, and validation notes. Repository data contains 7,603 training transitions across 400 episodes and 719 development transitions across 60 episodes; some development episodes start with supplied wood and are diagnostic only. Training/dev/final map seed ranges are 2000–2199 / 3000–3019 / 4000–4039.

Tasks are wood pickaxe (32 actions), stone pickaxe (72), wood sword (32), stone sword (72). Assisted pickaxe runs use 20 BC epochs on ordinary training maps plus intermediate crafting rewards. Sword runs have no matching demonstrations and use zero BC epochs. Plain PPO and assisted PPO are separate conditions; neither is the VLM A2C experiment.

Colab runs requested 2,000,384 transitions per task per condition. Historical best **development** results for assisted runs were 20/20 wood pickaxe, 19/20 stone pickaxe, 20/20 wood sword, and 3/20 stone sword. These are checkpoint-selection scores, not verified final-test results. All eight training tasks completed according to logs; the final combined archive was not retrieved and verified after a Drive write issue.

[Colab notebook](https://colab.research.google.com/github/pakhomovee/embodied-ai-vlm/blob/codex/ppo-baseline/notebooks/ppo_baseline_colab.ipynb). Outputs: `/content/drive/MyDrive/craftax/ppo-suite-seed20` and `assisted-suite-seed20`. Use the branch's `finish --skip-training` recovery workflow to package existing valid results.

## 2. Completed verification and actual results

- Latest local runtime: **34 Python tests passed, zero skips**, plus production viewer JavaScript syntax/Play test and Python compilation. Server runtime `5083ade`: 33 tests passed. These are implementation checks, not a winning-policy claim.
- Real two-block GPU smoke completed with finite losses/gradients, weight publication, checkpoint, and continuous replays.
- Old GRPO update 20 took about 2,555 seconds, including 766 seconds training, for 64 completed episodes. Block updates observed roughly 79–120 seconds for 64 transitions. **Different batch sizes and objectives: this is shorter feedback latency, not an equal-work throughput or learning-speed comparison.**
- After action-format fixes, the first 256 actions in run 002 had 252 valid actions (98.4%), versus 45.3% invalid in a recent 384-action sample from run 001. Samples were not matched seeds; this is an output-format observation, not gameplay improvement. Run 003's last recorded block had 20.3% invalid actions, so validity is not uniformly solved.
- Frozen version 60, memory off: **0/16 wood-pickaxe successes** within 64 actions on seeds 5000–5015. The memory-on arm failed with OOM and is not a completed comparison.
- **No completed matched pre/post evaluation currently proves VLM learning or winning.** Native rewards and plausible actions alone do not establish this.

## 3. Server state and artifacts

Server: `ssh ubuntu@36.103.203.88` (authenticate privately; no password is stored here). Four RTX 5090 GPUs. Python environments: `/data/envs/rl/bin/python` for torch/engine/trainer; `/data/envs/harness/bin/python` for CPU Craftax collector/viewer/evaluation. Model: `/data/models/Qwen3.5-0.8B`.

At **2026-12-08 12:59 CST**, SSH worked, no tmux server remained, evaluation port 8103 was offline, and the last saved run-003 metric was **version 69** (87.70 seconds/block). The intended v80 snapshot did not exist. Treat later deployment notes below as authoritative for restart status.

| Artifact | Location / meaning |
|---|---|
| Old GRPO checkpoint | `/data/craftax-rl/checkpoints/rl-001/latest.pt`, update 20, preserved |
| Initial block run | `/data/craftax-a2c/runs/block-a2c-001`, stopped at v35 |
| Action-format run | `/data/craftax-a2c/runs/block-a2c-002`, stopped cleanly at v60 |
| Memory run | `/data/craftax-a2c/runs/block-a2c-003`, last metric v69; checkpoint must be inspected before restart |
| Memory runtime checkout | `/data/craftax-a2c-v3`, `5083ade` |
| Evaluation baseline | `/data/craftax-a2c/runs/memory-eval-v60/off`, complete; `on` incomplete |
| Logs | `/data/logs/` |

Disk `/data` is only 216 GB. Check `df -h /data`; a full checkpoint is about 9.6 GB and atomic replacement needs temporary space. Only the disposable smoke checkpoint/weight exports were deleted to recover space; its metrics and replays remain. Avoid deleting real training checkpoints.

### Latest deployment status — 2026-12-08 13:08 CST

- Deployed **`51e43da`** to `/data/craftax-a2c-v6`; all **34 tests passed on the server**. Loaded the full run-003 checkpoint successfully and confirmed **version 69**, including actor, critic and optimizer state.
- A colleague started `qvl0`–`qvl3` on all four GPUs. **At the user's request these jobs are left running. Our training and evaluation engines were stopped; no new training/evaluation run is active.** Do not stop the colleague's jobs or launch competing GPU workloads without coordination.
- Our viewer is running in tmux `a2c-viewer` on **server port 8772**, HTTP 200 verified. Port 8770 belongs to the other viewer. Current laptop tunnel: `ssh -N -L 127.0.0.1:8771:127.0.0.1:8772 ubuntu@36.103.203.88`. Open http://127.0.0.1:8771/ . Replace any old tunnel forwarding 8771 to 8770.
- Removed superseded actor exports v32/v33 from run 001, v58/v59 from run 002, and v67/v68 from run 003. Retained all full training checkpoints, latest exports per run, and replays. Disk free space is now approximately **31 GB**.

### Exact restart commands once GPUs 0 and 1 are available

These commands use the already deployed, tested checkout. They restart learned state from v69 in **fresh games**, seed 3000, and run **11 updates to v80**. Stopping there preserves the predeclared evaluation checkpoint without a capture watcher. They do not stop any other job. Run once; `block-a2c-004` must not already exist. Verify GPU availability with your colleague and `nvidia-smi` first.

```sh
ssh ubuntu@36.103.203.88
cd /data/craftax-a2c-v6
nvidia-smi
df -h /data
# Only continue after GPUs 0 and 1 have been released.
test ! -e /data/craftax-a2c/runs/block-a2c-004 || exit 1
tmux new-session -d -s a2c-engine 'cd /data/craftax-a2c-v6 && CUDA_VISIBLE_DEVICES=0 TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.engine_server --port 8102 --max-games 8 --kv-reserve-gb 12 > /data/logs/a2c-v6-engine.log 2>&1'
# Wait for startup, up to ten minutes; inspect the engine log if this fails.
ready=0
for attempt in $(seq 1 120); do
  if curl -fsS --max-time 2 http://127.0.0.1:8102/v1/stats; then ready=1; break; fi
  sleep 5
done
[ "$ready" = 1 ] || exit 1
tmux new-session -d -s a2c-train 'cd /data/craftax-a2c-v6; TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.block_train --directory /data/craftax-a2c/runs/block-a2c-004 --endpoint http://127.0.0.1:8102/v1 --device cuda:1 --envs 8 --horizon 8 --updates 11 --seed 3000 --reply-tokens 96 --history-turns 8 --history-chars 16000 --init-checkpoint /data/craftax-a2c/runs/block-a2c-003/checkpoint.pt > /data/logs/a2c-v6-train.log 2>&1; echo $? > /data/logs/a2c-v6-train.exit'
tmux ls
tail -f /data/logs/a2c-v6-train.log
```

Ctrl-C exits `tail`, not the detached trainer. Inspect `/data/craftax-a2c/runs/block-a2c-004/status.json` and `metrics.jsonl` for progress; successful completion must have exit code 0 and final version 80. Select run 004 in the viewer. Request an orderly stop with `touch /data/craftax-a2c/runs/block-a2c-004/STOP`. The final export is `/data/craftax-a2c/runs/block-a2c-004/weights/weights_v80.safetensors`.

### Exact evaluation startup once GPU 2 is available

Run from `/data/craftax-a2c-v6`. This starts the fixed v60 baseline with memory enabled. It does not train or modify weights.

```sh
tmux new-session -d -s memory-eval-engine 'cd /data/craftax-a2c-v6 && CUDA_VISIBLE_DEVICES=2 TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.engine_server --port 8103 --max-games 16 --kv-reserve-gb 12 --weights /data/craftax-a2c/runs/block-a2c-002/weights/weights_v60.safetensors --version 60 > /data/logs/memory-eval-engine-v6.log 2>&1'
ready=0
for attempt in $(seq 1 120); do
  if curl -fsS --max-time 2 http://127.0.0.1:8103/v1/stats; then ready=1; break; fi
  sleep 5
done
[ "$ready" = 1 ] || exit 1
tmux new-session -d -s memory-eval 'cd /data/craftax-a2c-v6; /data/envs/harness/bin/python -m craftax_rl.eval_checkpoint --directory /data/craftax-a2c/runs/eval-v60-memory --endpoint http://127.0.0.1:8103/v1 --version 60 --seed 5000 --seeds 16 --steps 64 --history-turns 8 --history-chars 16000 > /data/logs/eval-v60-memory.log 2>&1; echo $? > /data/logs/eval-v60-memory.exit'
```

Wait for `/data/logs/eval-v60-memory.exit` to contain `0` and `evaluation.json` to exist before switching the engine. After training reaches v80, with no evaluation sessions active:

```sh
curl --fail-with-body -sS http://127.0.0.1:8103/v1/weights -H 'Content-Type: application/json' -d '{"path":"/data/craftax-a2c/runs/block-a2c-004/weights/weights_v80.safetensors","version":80}'
# Proceed only if the response is {"ok": true, ...}.
tmux new-session -d -s memory-eval 'cd /data/craftax-a2c-v6; /data/envs/harness/bin/python -m craftax_rl.eval_checkpoint --directory /data/craftax-a2c/runs/eval-v80-memory --endpoint http://127.0.0.1:8103/v1 --version 80 --seed 5000 --seeds 16 --steps 64 --history-turns 8 --history-chars 16000 > /data/logs/eval-v80-memory.log 2>&1; echo $? > /data/logs/eval-v80-memory.exit'
```

Once both evaluations complete, produce the paired report:

```sh
cd /data/craftax-a2c-v6
/data/envs/harness/bin/python - <<'PYREPORT'
import json
from pathlib import Path
from craftax_rl.eval_memory import compare
root = Path('/data/craftax-a2c/runs')
before = json.loads((root/'eval-v60-memory/evaluation.json').read_text())
after = json.loads((root/'eval-v80-memory/evaluation.json').read_text())
report = {'baseline_version': 60, 'trained_version': 80,
          'note': 'off_mean = v60; on_mean = v80; both use memory; training restarted from v69 in fresh games',
          'comparison': compare(before['scores'], after['scores'])}
(root/'v60-v80-comparison.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
PYREPORT
```

## 4. Remaining work — priority order

1. **Restore running services after the interruption**, verify checkpoint version, use a fresh run directory and a versioned code checkout. Do not edit/pull the checkout beneath a running trainer. Reboot kills tmux; ordinary SSH disconnect does not.
2. **Complete a matched learning evaluation:** frozen v60 versus the predeclared v80 checkpoint, both with history 8/16000, seeds 5000–5015, 64-action cap, same model and decoding settings. Preserve v80 before rolling exports prune it. Restarting games changes training trajectories; record that interruption. The original v80 capture watcher was lost.
3. Report all four crafting success counts, achievements, returns, invalid rates, repeated-action diagnostics, paired differences and uncertainty. Keep the memory off/on ablation separate from the before/after training comparison. Never report a partial/OOM run as a completed result.
4. **Achieve and verify task success.** If held-out crafting remains zero, investigate exploration, sparse rewards, task-directed curriculum/shaping or demonstration initialization and visual/action grounding. These are proposed next experiments, **not already implemented in the VLM trainer**. Native-reward A2C alone has not demonstrated the requested win. Predeclare protocol changes and keep unassisted/assisted results separate.
5. Repeat promising results on more held-out maps and independent training seeds. Sixteen maps is an initial check, not robust final evidence.
6. Recover and verify the separate PPO final-test archive from Drive. Development wins must not substitute for final evaluation.

## 5. Commands for takeover

### Inspect and view

```sh
ssh ubuntu@36.103.203.88
tmux ls
nvidia-smi
df -h /data
# Use the latest run name in the deployment addendum below:
tail -2 /data/craftax-a2c/runs/block-a2c-003/metrics.jsonl
```

From the laptop, keep the tunnel running:

```sh
ssh -N -L 127.0.0.1:8771:127.0.0.1:8772 ubuntu@36.103.203.88
```

Open http://127.0.0.1:8771/ . Select the latest run and an episode. Disable Live to scrub or replay older steps. If the tunnel dies, reconnect it before diagnosing the viewer.

### Training restart template (do not duplicate a running job)

Use a new directory each time. `--init-checkpoint` restores actor, critic, and optimizer state, **not exact live games**. The collector launches automatically. Start a private engine first (GPU 0 / port 8102), with `--max-games 8 --kv-reserve-gb 12`; trainer uses GPU 1. See [BLOCK_RL.md](BLOCK_RL.md) for full setup.

```sh
TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.block_train \
  --directory /data/craftax-a2c/runs/NEW_RUN \
  --endpoint http://127.0.0.1:8102/v1 --device cuda:1 \
  --envs 8 --horizon 8 --updates 100 --seed 3000 \
  --reply-tokens 96 --history-turns 8 --history-chars 16000 \
  --init-checkpoint /data/craftax-a2c/runs/block-a2c-003/checkpoint.pt
```

To stop safely: `touch /data/craftax-a2c/runs/NEW_RUN/STOP`. It exits after checkpoint/publication at the next completed block. Inspect `status.json`, metrics and process exit status. Removing STOP does not restart a finished process.

### Frozen evaluation

Use a separate engine on GPU 2 / port 8103 with the chosen `--weights`, `--version`, `--max-games 16 --kv-reserve-gb 12`. Never evaluate a moving training engine. Each output directory must be new.

```sh
/data/envs/harness/bin/python -m craftax_rl.eval_checkpoint \
  --directory /data/craftax-a2c/runs/eval-v60-memory \
  --endpoint http://127.0.0.1:8103/v1 --version 60 \
  --seed 5000 --seeds 16 --steps 64 \
  --history-turns 8 --history-chars 16000
```

Repeat at frozen v80 with a new directory after switching the idle dedicated engine's weights. Compare `evaluation.json` score arrays with `craftax_rl.eval_memory.compare`; its output keys `off_mean`/`on_mean` mean first/second inputs, so label them baseline/trained in the report. The tool refuses mismatched seed sets.

### Algorithm and flag boundaries

| Choice | Entry point | Important controls |
|---|---|---|
| Original GRPO | `craftax_rl.train` + `rollout` | `--credit episode` (default), completed episodes |
| Turn credit | same | `--credit turn --gamma 1 --max-staleness 0`; fresh objective directory |
| Early block updates | `craftax_rl.block_train` | `--horizon`, `--envs`, `--gamma .99`, `--gae-lambda .95`; learned critic |
| Invalid reply cutoff | legacy `craftax_rl.rollout` only | `--invalid-loop-limit 0` off; `3` example on |
| Block memory | `block_train`, `block_rollout`, evaluation | `--history-turns 8 --history-chars 16000`; turns 0 disables |
| GPU temporary headroom | `craftax_rl.engine_server` | `--kv-reserve-gb 12` for long-history evaluation |

For complete legacy launch commands see [HANDOFF_START_HERE.md](HANDOFF_START_HERE.md). Its historical deployment status is superseded here.

## 6. Change trace / code map

| Commit | Change / key files |
|---|---|
| `7ddb875` | Complete-record and update guards: `records.py`, trainer |
| `a6853c6` | Reuse individual rollout slots: `scheduling.py`, rollout |
| `37f7711` | Turn credit and short-block actor–critic: `credit.py`, `block_credit.py`, `block_train.py`, `block_rollout.py` |
| `68dfa12` | Team commands and algorithm boundaries |
| `75c3862` | Continuous block episode records for viewer |
| `1902761` | Replacement-server deployment trace |
| `fee09eb` | Replay controls, live phases, action completion: `action_format.py`, engine, viewer |
| `6014bd1` | Recorded action-format observations |
| `ec8a2c1` | Bounded history across turns/updates: `history.py`, collector/trainer/tests |
| `5083ade` | Frozen memory ablation: `eval_memory.py` |
| `9002a74` | Held-out checkpoint evaluator: `eval_checkpoint.py` |
| `e326405` | Configurable prefill memory headroom: `engine_server.py` |

Tests cover credit mathematics/masks, version checks, record publication, scheduling, history bounds/reset behavior, action parsing, replay continuity/HTTP endpoints, evaluation scoring and comparison. Consult [RL_VERIFICATION.md](RL_VERIFICATION.md) for earlier chronological checks and [BLOCK_RL.md](BLOCK_RL.md) for algorithm details. All older throughput, validity and development scores must retain their stated limitations.
