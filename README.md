> **Latest completed work, remaining work, results and server commands: [TEAM_HANDOFF.md](TEAM_HANDOFF.md).** Deployment statements below may be historical.

# craftax-rl: GRPO training of Qwen3.5-0.8B on Craftax-Classic

**Live deployment:** [replacement server, verified GPU smoke and replay access](SERVER_RUN.md).

**Taking over? Start with [the team handoff guide](HANDOFF_START_HERE.md)** for complete launch commands, option defaults, cutoff controls and outstanding GPU validation. Older server/run notes below are historical.

Handoff notes for the next agent (written 2026-12-07). Read [`PLAN.md`](PLAN.md) first: it holds the design and the
user's decisions. This file describes what was actually built, how to run and check it, the state of the live run,
and the open issues.

## Alternative RL options (2026-12-08)

The user authorized two additional experiments after the original design below:

- [Short-block A2C with a learned critic and GAE](BLOCK_RL.md): updates before episodes finish, then continues the same games.
- [Per-turn reward-to-go credit and verification trace](RL_VERIFICATION.md): retains completed-episode collection with finer credit assignment.

These are explicit alternatives; the original GRPO defaults remain available. CPU verification is documented in the trace; GPU smoke tests and learning comparisons are still pending.

## 1. Goal and the user's decisions

Train a vision-language model to play Craftax-Classic with GRPO, following the PEAR paper's recipe. Decisions that
are fixed (from the user; do not change without asking):

- Model: Qwen3.5-0.8B (hybrid: 6 full-attention layers, 18 Gated DeltaNet linear-attention layers), full fine-tuning
  **including the vision encoder**.
- Each turn the model reads the result of its last action, the reward, new achievements and the current 576x576 frame
  (324 image tokens); it thinks, then answers with one JSON object `{"action": "..."}`.
- Thinking is capped at **1,024 tokens**. At the cap, **budget forcing** inserts `\n</think>\n\n` and that turn gets an
  extra reward of **-1**, recorded separately from Craftax's reward. The reply after `</think>` is capped at **20 tokens**.
- Past thinking is kept in the context. The context is **the system prompt plus the last 100 full rounds**, kept by
  **KV-cache eviction** (no re-processing). Kept tokens are renumbered StreamingLLM-style: only the system prompt's keys
  are re-rotated. Training reproduces exactly the same mechanism.
- Reward: standard Craftax (+1 per new achievement, +0.1 x health change) plus the -1 penalties. Episodes run until
  death or Craftax's 10,000-step limit. Standard Craftax-Classic, mobs on.
- RL: GRPO, 8 games per group from one world seed, DAPO filter (drop groups with all-equal returns), Score Centering
  for the sampler/trainer gap (top-k = 32), REINFORCE without clipping, token-mean loss, no KL or entropy terms,
  AdamW lr 1e-6, sampling at temperature 1.0 over the full distribution, fully asynchronous.
- Metrics and live games are shown in the craftax-rl viewer (no wandb).
- Working style: explain things simply, link to code, ask the user before changing design decisions, and never store
  passwords (the SSH key is installed).

## 2. Server

- `ssh -i ~/.ssh/gpu5090 ubuntu@36.103.203.86` (hostname ecs-dylnvhkm): 4x RTX 5090 (32 GB, 99 KB shared memory per
  SM), 472 GB RAM, 56 cores, passwordless sudo. Outbound internet is poor: use the BFSU PyPI mirror and hf-mirror.
- Everything lives on the data disk `/data` (label `data`, in `/etc/fstab`): models in `/data/models`
  (Qwen3.5-0.8B, Qwen3.5-2B, InternVL3_5-8B-HF), code in `/data/craftax-rl`, logs in `/data/logs`.
- Python environments (uv, Python 3.12.16; uv is `~/.local/bin/uv`):
  - `/data/envs/rl`: torch 2.15 cu132, transformers 5.22.2, flash-linear-attention 0.6.1, triton 3.9. Runs the engine,
    the trainer and all `scripts/test_*.py`.
  - `/data/envs/harness`: JAX (CPU) + Craftax + httpx. Runs the harness, `play.py`, `rollout.py`, the viewer.
    No torch.
  - `/data/envs/vllm`, `/data/envs/gpu`: older (vLLM, Flamingo); not used by the RL code.
- Deploy local edits: `rsync -az -e "ssh -i ~/.ssh/gpu5090" --exclude runs --exclude .git ./ ubuntu@36.103.203.86:/data/craftax-rl/`
- Set `TRITON_DEFAULT_FP_FUSION=1` to silence a Triton warning. `py-spy` cannot read this Python build; profile with
  cProfile or `torch.profiler`.

## 3. Code map

Original harness (see PLAN.md section 2): [`env.py`](craftax_rl/env.py) (game), [`prompts.py`](craftax_rl/prompts.py)
(rules and per-turn messages), [`models.py`](craftax_rl/models.py) (profiles), [`agent.py`](craftax_rl/agent.py)
(episode loop), [`play.py`](craftax_rl/play.py) (CLI), [`viewer.py`](craftax_rl/viewer.py) +
[`viewer.html`](craftax_rl/viewer.html).

New code:

| File | What it does |
|---|---|
| [`qwen35/model.py`](craftax_rl/qwen35/model.py) | `Qwen35`: loads the HF checkpoint (parameter names = HF names minus prefixes, MTP head ignored). Shared layer pieces (`FullAttention.project/output`, `GatedDeltaNet.conv/split/gates/output`, `Layer.finish`). `rope()`: M-RoPE with angles in float64 reduced mod 2π (absolute positions reach millions). `image_embeds()`: vision tower with attention batched over frames (bit-exact with HF). Parameters stay bf16; rotary buffers stay float64/float32. |
| [`qwen35/tokens.py`](craftax_rl/qwen35/tokens.py) | `Chat`: builds the token stream exactly as the chat template renders it (system, user text + `<|vision_start|>` + 324 `<|image_pad|>` + `<|vision_end|>` + generation prompt `<|im_start|>assistant\n<think>\n`). `positions()`: vectorized 3D positions (an image advances the position by 18, not 324). |
| [`qwen35/chunked.py`](craftax_rl/qwen35/chunked.py) | Trainer forward: an episode in chunks of whole rounds. One `flex_attention` call per full-attention layer, with a mask in which round r sees rotated copy "delta[r]" of the system prompt keys, rounds window[r]..r-1, and itself causally. Carries the system prompt's unrotated keys, the visible window's keys/values, and the GDN conv/recurrent states between chunks, detached (truncated backprop). `stream_from_record()` turns an engine record into a `Stream`. |
| [`qwen35/kernels.py`](craftax_rl/qwen35/kernels.py) | Triton: `paged_attention` (KV in 64-token blocks; per game: system-prompt blocks + a ring of window blocks; split-K + combine; used for both prefill and decode) and `gdn_decode` (one token per game, state pool updated in place). |
| [`engine.py`](craftax_rl/engine.py) | `Engine`: one session per game. Per turn: evict rounds older than the window (free blocks, re-rotate system keys from the stored unrotated copy), prefill the new user message + frame (batched across games), then all games decode one token per step through CUDA graphs per batch bucket. Inserted tokens (budget forcing, the reply-cap `<|im_end|>`, the template newline) go through a feed queue and are marked not sampled. Records per sampled token: log-prob, top-32 ids/log-probs, weight version. KV memory overflow swaps the newest session to CPU. `save_record()` writes `<episode_dir>/rollout.pt` atomically on session close. |
| [`engine_server.py`](craftax_rl/engine_server.py) | OpenAI-style streaming chat API around the engine (`reasoning_content` / `content` deltas, final chunk has `budget_forced`), plus `POST /v1/sessions/close`, `POST /v1/weights {path, version}`, `GET /v1/stats`, `GET /v1/models` (reports the weight version). |
| [`trainer.py`](craftax_rl/trainer.py) | `Trainer`: bf16 model + float32 master weights + AdamW (wd 0.01, grad clip 1.0). `episode()`: chunked forward/backward with gradient checkpointing; loss = -A·(log p_y - Σ_head sg[q - ρ p] log p) / (sampled tokens in the batch) (Score Centering, eq. 8 of arXiv 2609.20807). Chunk size shrinks for long windows (`window_budget`). `all_reduce_grads()`, `step()`, `export()` (bf16 safetensors for the engines). `group_advantages()`: (R - mean)/std, None if std = 0. |
| [`rollout.py`](craftax_rl/rollout.py) | Rollout manager (harness env): keeps the engines full of groups (8 games, one seed), episodes in `runs/<run>/g<group>-r<i>/`; writes `runs/<run>/groups/ready/g<group>.json` when a group is done; pauses new groups while `--max-ready` groups wait for the trainer. |
| [`train.py`](craftax_rl/train.py) | Training loop, one process per trainer GPU (NCCL, 24 h timeout). Rank 0 takes the oldest `--groups-per-step` ready groups, drops stale (> `--max-staleness` versions) and all-equal groups, splits episodes by size; gradients are summed; same AdamW step everywhere; rank 0 pushes weights to the engines, appends to `runs/<run>/metrics.jsonl`, saves `checkpoints/<run>/latest.pt` every 5 steps (resumed automatically), and prunes episodes (keeps 1 group in `--keep-every`). |
| [`scripts/launch_rl.sh`](scripts/launch_rl.sh) | Starts engines, trainer and rollout in tmux. |

Harness changes: profile `qwen3_5_engine` (temperature 1.0, thinking 1,024, reply 20, `sessions`, `incremental`
= send only the newest two messages, `budget_penalty=-1.0`, `window_rounds=100`). `agent.py` sends
`max_thinking_tokens`/`max_reply_tokens`, records `budget_forced` and `penalty` per step, and `penalty_total` /
`rl_return` (= `episode_return` + penalties) per episode; `episode_return` stays Craftax's reward. `context_reply` is
the harness's reconstruction `<think>\n{thinking}\n</think>\n\n{answer}` (display only; the engine never reads it).

Viewer: lists only the selected run's newest 400 episodes, greys out rounds outside the window at the selected step,
marks budget-forced turns, and has a **Training metrics** view charting `metrics.jsonl`. `viewer.html` is reread per
request; `viewer.py` changes need a restart of tmux `rlviewer`.

## 4. Checks (all passed; scripts in `scripts/`, run with `/data/envs/rl/bin/python` from `/data/craftax-rl`)

| Script | Result |
|---|---|
| `test_model.py` | Tokens and 3D positions identical to HF's chat template and `get_rope_index`. Against HF in fp32: our bf16 error = HF bf16 error (KL 0.00058 vs 0.00059); 3 chunks with carried state add nothing. |
| `test_kernels.py` | Paged attention (decode, prefill, split) and GDN decode vs PyTorch: errors at bf16 rounding. |
| `test_engine.py [--no-graphs]` | Two games, window 2 rounds (evictions from round 3). Engine vs trainer vs a slow dense reference: mean \|Δ log-prob\| ≈ 0.02 (check 2); budget forcing at the cap and reply ≤ 20 sampled tokens (check 3). |
| `check_sampling.py` | Engine first-turn thinking lengths match HF `generate` at temperature 1.0. |
| `test_trainer.py runs/<run>` | Trainer vs engine log-probs on recorded games: mean 0.004–0.018 (check 1); backward speed. |
| `test_trainer_memory.py <rollout.pt>` | Peak memory on one long episode (216k tokens: 14.6 GB before optimizer state). |
| `bench_engine.py`, `profile_prefill.py`, `profile_trainer.py` | Speed (section 5). |

Also verified on the live run: across all recorded rounds, at most 20 sampled tokens follow `</think>`.

## 5. Measured performance (one GPU each)

- Engine decode step: 9.4k generated tok/s at 64 games with 2k-token windows; 649 tok/s at 8 games with 145k-token
  windows. Decode is bound by reading each game's KV cache (12 KB per token). KV pool ≈ 2.1M tokens per GPU.
- Prefill ≈ 11 ms GPU per turn at short windows (vision 4.3 ms per frame, LM 7 ms); at long windows the attention of
  the new ~420 tokens over the window dominates. Prefills wait to batch (`prefill_batch=8`, `prefill_wait=0.3` s).
- At temperature 1.0 the model often thinks briefly after a few turns (it copies its own pattern), but many turns still
  hit the cap (about 1 in 5-20). Rounds are ~450-1,450 tokens; games so far last ~50-360 steps.
- Live engine (rl-001, ~44 games, windows of tens of thousands of tokens): 16 ms per decode step, prefill 33% of engine
  time, ≈ 8 rounds/s.
- Trainer: 2.6-8k tokens/s per GPU forward+backward (≈ 25% of peak FLOPs; slow for long windows); flex attention
  needs small backward tiles on the 5090 (`FLEX_OPTIONS` in chunked.py).
- One training step = 8 groups x 8 games ≈ 12k rounds, ≈ 7.8M tokens, ≈ 3M sampled tokens; expected 15-25 min per step.

## 6. Live run `rl-001` (started 2026-12-07 19:00)

- Layout: **1 engine (GPU 0) + 3 trainers (GPUs 1-3)**, chosen from the measurements (PLAN.md planned 3+1 with a 2+2
  fallback; the trainer was the bottleneck at short windows, the engine at long windows; 2+2 is about equivalent).
- Settings: `--groups-per-step 8 --chunk-tokens 12288`, max staleness 4, lr 1e-6; rollout `--games-per-engine 48
  --max-ready 8`.
- tmux sessions on the server: `eng0`, `trainer`, `rollout`, `rlviewer` (port 8770, forwarded to the user's machine:
  `ssh -i ~/.ssh/gpu5090 -f -N -L 127.0.0.1:8770:127.0.0.1:8770 ubuntu@36.103.203.86`).
- Logs: `/data/logs/rl-001-{eng0,train,rollout}.log`. Metrics: `/data/craftax-rl/runs/rl-001/metrics.jsonl`. Groups:
  `runs/rl-001/groups/{ready,done,filtered,stale,failed}/`. Checkpoints: `/data/craftax-rl/checkpoints/rl-001/latest.pt`.
  Engine weights: `/dev/shm/craftax_rl/rl-001/`.
- History: the first trainer start died of an NCCL timeout while waiting for groups (fixed: 24 h timeout); the second
  ran out of memory on long episodes (fixed: compiled `create_block_mask` + window-dependent chunk size). At handoff
  (20:32) the trainer was in its **first step** (GPUs 1-3 at 100%, no new OOMs); no `metrics.jsonl` row yet.
- Local watcher: `~/.grok/long-running-background-tasks/watch_rl.sh rl-001` (prints FAILED / ACTION_REQUIRED on a
  dead tmux session, new error lines, or the first step).
- Start: `ROLLOUT_ARGS="--games-per-engine 48 --max-ready 8" scripts/launch_rl.sh rl-001 0 1,2,3 --groups-per-step 8 --chunk-tokens 12288`
- Restart only the trainer (resumes from `latest.pt`):
  `tmux kill-session -t trainer` then start it as in `launch_rl.sh` with the same arguments.
- Gotcha: rank 0 moves groups from `ready/` to `done/` when it plans a step, before training on them. If the trainer
  dies mid-step, move back the groups whose `rollout.pt` files still exist (run from `/data/craftax-rl`; group files
  hold paths relative to it):
  `for f in runs/rl-001/groups/done/*.json; do d=$(python3 -c "import json;print(json.load(open('$f'))['dirs'][0])"); [ -f "$d/rollout.pt" ] && mv "$f" runs/rl-001/groups/ready/; done`
- Restarting an engine kills its in-flight games (their groups fail and are discarded); restarting `rollout`
  abandons its in-flight groups.

## 7. Open items

1. **Check 5 (learning sanity) is not done**: watch `return_mean`, `achievements_mean`, `forced_rate`, `logp_diff`,
   `entropy` over the first steps (viewer → Training metrics). `logp_diff` should stay around 0.01-0.02.
2. **Throughput** (~15-25 min per step) is dominated by the 100-round window (KV reads in decode, window attention in
   prefill and training) and by training the vision encoder. Levers that are the **user's decisions**: a shorter
   window, smaller frames (288 px = 81 tokens), an fp8 KV cache (more engine capacity; adds mismatch that Score
   Centering is meant to absorb), batch size per step. Engineering levers: `torch.compile` of the trainer's layer pieces
   (many small elementwise kernels; GPU ~75% busy), async engine scheduling (overlap Python bookkeeping with the GPU),
   batched conv in prefill.
3. Observed behavior: after budget forcing the model often replies with ```` ``` ```` instead of the JSON (invalid →
   NOOP); in 2 of 758 forced turns it wrote `<think>` again. This is what training should improve.
4. The viewer's "prompt N tok" is the game's total stream length (including evicted rounds), not the window size.
5. Very long games (thousands of steps) will exceed the staleness limit and be dropped; `--max-staleness` may need
   raising later.
6. Milestone 7 of PLAN.md (4-GPU run, throughput measured, batch chosen) is effectively done with the layout above.
