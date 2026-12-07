# Craftax RL with Qwen3.5-0.8B: plan

Status: plan for review, Dec 7, 2026. Nothing in section 3 onward is implemented yet.

This document has three parts:

1. [What we decided](#1-decisions-so-far), and why.
2. [What already exists in `craftax-rl`](#2-what-exists-today-in-craftax-rl), file by file, with the numbers we measured.
3. [What we will build](#3-what-we-will-build): an inference engine and a GRPO trainer that share one model implementation, with a sliding window kept in the KV cache.

Terms used throughout:

- **Round**: one user message (game feedback plus the current frame) and the model's reply to it (thinking plus answer).
- **KV cache**: the per-token keys and values that attention layers store, so earlier tokens do not have to be recomputed.
- **Rollout**: one complete game played by the model.
- **GRPO** (Group Relative Policy Optimization): play several games from the same starting world, score each game, and push the model toward the tokens of games that scored above the group average.

---

## 1. Decisions so far

| Topic | Decision |
|---|---|
| Model for the first experiments | **Qwen3.5-0.8B** (a vision-language model; hybrid design with 6 full-attention layers and 18 linear-attention layers) |
| Rules given to the model | The short rule file the user wrote, ending with an output-format section ([`prompts.py`](craftax_rl/prompts.py)) |
| Output format | Thinking, then a reply that is exactly one JSON object, for example `{"action": "DO"}` |
| Per turn, appended to the context | The result of the last action, the reward, any new achievements, and the current frame |
| Thinking | Thinking mode on; **at most 1,024 thinking tokens per turn** |
| Thinking that reaches 1,024 tokens | **Budget forcing**: insert `</think>` and let the model write its reply. That turn gets an **extra reward of −1** |
| Reply | **At most 20 tokens** |
| Past thinking | **Kept in the context** (never dropped) |
| Context window | **The system prompt, always at the beginning, plus the last 100 full rounds.** No marker where old rounds were removed |
| How the window slides | **KV-cache eviction**: when a round leaves the window, its cached keys and values are deleted. Nothing is reprocessed. Training uses the same mechanism |
| Positions after eviction | **Renumbered so kept tokens sit together** (as in StreamingLLM), so position distances stay within the model's trained range |
| Reward | Craftax's standard reward (+1 per newly unlocked achievement, +0.1 × change in health), plus the −1 budget-forcing penalty |
| Episode length | Until death or Craftax's 10,000-step limit |
| Environment | Standard Craftax-Classic: zombies, skeletons and cows enabled |
| RL algorithm | GRPO, following the PEAR paper's recipe (section 3.4) |
| Hardware | **4 × RTX 5090** (32 GB each) |
| Inference engine | **Our own PyTorch engine**, sharing its model code with the trainer, after checking existing engines (section 3.2) |
| Flamingo | Set aside for now |

---

## 2. What exists today in `craftax-rl`

`craftax-rl` is a harness: it makes chat models play Craftax, records every step, and shows the games in a browser. It talks to any server that offers the OpenAI-style streaming chat API, so the same code drives vLLM, our Flamingo server, and later our own engine.

### 2.1 Files

| File | What it does |
|---|---|
| [`craftax_rl/env.py`](craftax_rl/env.py) | The game. `Craftax` wraps Craftax-Classic (standard settings) with compiled JAX functions for reset, step and render. Frames are rendered at 64 pixels per tile (576×576) or 16 (144×144). `outcome()` turns the state before and after an action into the text the model reads, for example `used DO on tree, tree became grass, wood +1`. |
| [`craftax_rl/prompts.py`](craftax_rl/prompts.py) | What the model reads. `RULES` is the user's rule file plus the output format. `INTERNVL_THINKING` is InternVL's official thinking-mode system prompt. `first_turn()` and `feedback()` write each user message. |
| [`craftax_rl/models.py`](craftax_rl/models.py) | One `Profile` per model family: sampling settings, thinking budget (`max_tokens`), reply cap (`reply_tokens`), context limit, frame size, whether past thinking is kept, and the planned `window_rounds` setting (defined but not used yet). Profiles: `internvl3_5`, `internvl3_5_rl`, `qwen3_5`, `flamingo_pair`. |
| [`craftax_rl/agent.py`](craftax_rl/agent.py) | The episode loop. `play_episode()` builds the conversation, streams each reply, separates thinking from the answer (`split_reply`), parses the action JSON (`parse_action`; an invalid reply becomes NOOP), steps the game, appends feedback and the new frame, and stops on death, the step limit, or a full context. `ModelClient.chat()` streams the reply and enforces the 20-token reply cap. `Recorder` writes `meta.json`, `steps.jsonl`, the frames, and `live.json` (the turn in progress). |
| [`craftax_rl/play.py`](craftax_rl/play.py) | Command line. Runs many episodes at once (seeds × rollouts per seed) and writes them to `runs/<run>/<episode>/`. |
| [`craftax_rl/viewer.py`](craftax_rl/viewer.py), [`viewer.html`](craftax_rl/viewer.html) | The browser viewer. Left: runs and episodes. Middle: frame, playback controls, return curve, vitals, inventory, achievements. Right: the full context in order (system message, then user, assistant and game-step blocks), with live thinking for the turn in progress. |
| [`craftax_rl/flamingo_server.py`](craftax_rl/flamingo_server.py) | Server for the user's two-frame DINOv3 + Qwen3-0.6B Flamingo model. One session (KV cache) per game; images enter a two-slot stream instead of becoming tokens. Static per-session cache, decoding that reads only the used part of the cache, and one CUDA graph per 1,024-token bucket: 244 tokens/s at a 500-token context (31 before). Its structure is the starting point for the new engine. |
| [`scripts/serve_vllm.sh`](scripts/serve_vllm.sh) | Starts vLLM with our settings: prefix caching, 8-bit KV cache, configurable port, GPU-memory share, context length and images per request. |
| [`templates/qwen3_5_keep_thinking.jinja`](templates/qwen3_5_keep_thinking.jinja) | Qwen3.5's chat template with one line changed so past turns keep their thinking. The stock template drops it. Made by [`scripts/make_keep_thinking_template.py`](scripts/make_keep_thinking_template.py). |
| `scripts/bench_flamingo.py`, `test_flamingo_fast.py`, `profile_flamingo_fast.py`, `kernels_flamingo.py` | Speed and correctness checks used while optimizing the Flamingo server. |

### 2.2 On the current server (one RTX 5090, `36.103.203.86`)

All work lives on the 220 GB data disk at `/data`:

- **Models** in `/data/models`: InternVL3.5-8B, Qwen3.5-0.8B, Qwen3.5-2B, all checked against published checksums.
- **Flamingo** files in `/data/flamingo`.
- **Python environments** in `/data/envs`: `gpu` (PyTorch, transformers), `vllm`, `harness`.
- **Recorded episodes** in `/data/craftax-rl/runs`.

Running services: vLLM for Qwen3.5-0.8B (port 8002) and Qwen3.5-2B (port 8003), both at their native 262,144-token context, and the viewer on port 8770, which is forwarded to the user's machine.

### 2.3 Measured numbers

| Measurement | Value |
|---|---|
| InternVL3.5-8B, vLLM, 8 games at once | ~700 generated tokens/s; KV cache 93,184 tokens |
| InternVL3.5-8B thinking per turn (154 turns) | mean 5,497 tokens; 53% of turns hit the 8,192 cap |
| Qwen3.5-0.8B, vLLM, 7 games at once | ~1,200 generated tokens/s; ~295 tokens/s for a single game |
| Qwen3.5-0.8B KV cache at 262,144 context (35% of the GPU) | 1,074,790 tokens |
| Qwen3.5-0.8B tokens per round, besides thinking | ~383 (324 for the 576×576 frame, ~60 feedback text, chat markers) |
| Qwen3.5-0.8B with thinking capped at 1,024 | at most ~1,427 tokens per round, so 100 rounds plus the system prompt ≈ 145,000 tokens |

---

## 3. What we will build

### 3.1 The context mechanism

For every turn the model sees:

```
[system prompt] [round t-100] ... [round t-1] [current user message + frame]
```

**Eviction.** When round *t − 101* leaves the window, its entries are deleted from the KV cache of the 6 full-attention layers. Kept tokens keep the cached values they were computed with. Those values were computed while the evicted rounds were still visible, so traces of old rounds remain. This matches StreamingLLM and llama.cpp's context shifting, and training reproduces it exactly.

**Linear-attention layers.** Qwen3.5's other 18 layers (Gated DeltaNet) keep one running state per game instead of per-token entries. Nothing can be removed from that state, so in these layers older rounds fade gradually instead of disappearing. This is a property of the model; the trainer reproduces it exactly.

**Positions.** Full-attention layers encode positions with rotary embeddings (RoPE). After an eviction, the kept tokens are renumbered to sit right after the system prompt. Evicted rounds always lie between the system prompt and the kept rounds, so:

- distances *between kept rounds* do not change;
- only the distance from kept tokens back to the system prompt shrinks.

The engine therefore re-rotates only the system prompt's cached keys, in place, by the number of evicted positions. RoPE is a rotation, so this is exact up to bf16 rounding. Image tokens use 3D positions (M-RoPE: time, height, width), and a shift moves all three components equally. A round's frame is always evicted together with its round.

### 3.2 Why our own engine

| Engine | Deletes the middle of a cache | Re-rotates positions | Hybrid Qwen3.5 |
|---|---|---|---|
| vLLM | Only an unmerged experimental PR ([#43374](https://github.com/vllm-project/vllm/pull/43374)) | Not included; [#45833](https://github.com/vllm-project/vllm/pull/45833) covers sliding-window models only | Not covered |
| llama.cpp | Yes (`seq_rm`) | Yes (`seq_add`) | Yes, with the behavior described in 3.1 |
| TensorRT-LLM | StreamingLLM removed from its PyTorch backend | — | Supported without eviction |
| SGLang | Nothing found | — | — |

llama.cpp has the right behavior, but RL needs the trainer to reproduce the engine's computation exactly, and a separate C++ implementation of a nonstandard mechanism makes that hard. It is also weaker at batching many games on one GPU. A PyTorch engine that **shares its model code with the trainer** makes consistency checkable, and we already built most of the server machinery for Flamingo.

What we borrow:

- the chunked and recurrent Gated DeltaNet kernels from `flash-linear-attention`, which vLLM also uses;
- in-place key re-rotation, as in vLLM #45833 and llama.cpp;
- CUDA graphs and reading only the used part of the cache, from our Flamingo server;
- batched decoding across games, as in vLLM.

### 3.3 Engine design

**Shared model code** (`craftax_rl/qwen35/`, new):

- **Full-attention layer** with two modes:
  - *engine*: a per-game cache holding the system prompt plus the windowed rounds, with eviction and system-prompt re-rotation;
  - *trainer*: a mask where each token sees the system prompt plus the rounds inside its window, with system-prompt keys at that round's shifted positions. This is computed as two attention calls whose softmax results are merged exactly (log-sum-exp merging).
- **Gated DeltaNet layer**: the chunked kernel for prompts and training, the recurrent step for decoding; state carried per game.
- **Vision encoder**: run once per frame; image tokens inserted with their 3D positions.

**Server** (`craftax_rl/engine_server.py`, new):

- the same streaming chat API as vLLM, so the harness, recordings and viewer work unchanged;
- one session per game: each turn processes only the new user message and frame;
- decoding with **budget forcing**: at 1,024 thinking tokens, insert `</think>`, then allow at most 20 reply tokens. The response reports `budget_forced: true`, and the harness adds the −1 reward;
- **batched decoding**: all running games advance one token per GPU step, using CUDA graphs captured per batch size and cache bucket;
- for RL, returns every sampled token's ID and log-probability (how likely the model found it), plus the weight version used;
- accepts new weights from the trainer between decoding steps.

**Harness changes**: a `qwen3_5_engine` profile; the −1 penalty recorded separately from Craftax's reward; the viewer greys out rounds outside the window at the selected step.

### 3.4 Trainer design (GRPO, following PEAR)

PEAR's recipe ([blog, Table A1](https://mit-han-lab.github.io/pear-blog/)):

| PEAR setting | Our version |
|---|---|
| GRPO, 8 rollouts per group | Same: 8 games from the same world seed form a group |
| DAPO group filter: skip groups where every rollout scored the same | Same: such groups carry no learning signal |
| Score Centering for the gap between rollout and training weights | Same; to implement from Marek & Ryabinin (2026), which I will read before coding |
| REINFORCE loss without PPO clipping ("bypass mode") | Same |
| Loss averaged over all generated tokens in the batch; no KL penalty, no entropy bonus | Same |
| AdamW, learning rate 1e-6, one update per step | Same, full fine-tuning (no LoRA): 0.8B fits on one GPU |
| Sampling at temperature 1.0 over the full distribution | Same during training (the 0.6 used for viewing is the model card's recommendation) |
| 128 groups × 8 per step | Smaller, set by measured throughput; first guess 16 groups × 8 = 128 games per step |
| Fully asynchronous training | Same (section 3.5) |

**Advantage.** Each game's return is Craftax's reward plus the −1 penalties. A game's advantage is its return compared with its group: mean subtracted, scaled by the group's standard deviation. Every generated token in that game (thinking and reply) gets that advantage. Feedback, frames and the system prompt are context only, with no loss.

**Long episodes.** An episode can last thousands of rounds, far too long for one training sequence. The trainer goes through each episode in order, in chunks of about 25 rounds. Between chunks it carries the window's cached keys and values and the linear-layer states, without gradients flowing back into earlier chunks (truncated backpropagation). Each token is processed once forward and once backward. The approximation: a turn's gradient does not change how earlier chunks were represented.

### 3.5 GPU layout: 3 playing, 1 training, asynchronous

Why not all 4 alternating between playing and training:

- Games last until death, so lengths range from about a hundred steps to thousands. A synchronous step waits for its longest game while the other GPUs sit idle.
- PEAR ran fully asynchronously for the same reason and corrected the resulting staleness with Score Centering alone.

How it works:

1. **GPUs 0–2** each run an engine and keep a full set of games going (as many as fit, likely 16 to 32 per GPU).
2. Finished games go into a **buffer**. When all 8 games of a group are finished, the group is ready (unless the filter drops it).
3. **GPU 3** trains whenever enough groups are ready, then sends the new weights to GPUs 0–2: about 1.6 GB in bf16, under a second over PCIe. Engines switch weights between decoding steps; every token records which weight version produced it.
4. A **staleness limit** discards groups whose games started more than *k* weight versions ago (*k* to be tuned).

If measurements show the trainer is the bottleneck, rebalance to 2 + 2.

**Throughput estimate (to verify).** The trainer needs about 6 × 0.8 billion floating-point operations per token, so one 5090 at a realistic 40% utilization trains roughly 5,000 to 10,000 tokens/s. vLLM reached ~1,200 generated tokens/s per GPU with 7 games; batched decoding over 16 to 32 games should give several thousand per GPU. Three engine GPUs and one trainer should therefore be roughly balanced. Both numbers are estimates until measured.

### 3.6 Checks before training for real

1. **Engine matches trainer** (the key test): for recorded episodes, the trainer's recomputed log-probabilities of the sampled tokens must match the engine's, within bf16 rounding, including after evictions.
2. **Eviction is correct**: the engine's outputs after eviction and re-rotation must match a slow reference that recomputes the same window semantics from scratch.
3. **Budget forcing and caps**: forced turns produce a reply of at most 20 tokens and receive −1.
4. **Speed**: generated tokens/s at 1, 8, 16 and 32 games; training tokens/s; time to send weights.
5. **Learning sanity**: on a short horizon, average return rises over the first steps.

### 3.7 Milestones

| # | Milestone | Done when |
|---|---|---|
| 1 | Shared Qwen3.5-0.8B model code (vision, Gated DeltaNet, windowed attention) | Matches Hugging Face's outputs on short sequences |
| 2 | Engine: sessions, eviction, re-rotation, budget forcing, caps | Checks 2 and 3 pass |
| 3 | Engine speed: batching and CUDA graphs | Check 4 meets the throughput assumptions |
| 4 | Harness and viewer integration | Live games in the viewer, rounds outside the window greyed out |
| 5 | Trainer: chunked forward/backward, GRPO loss, DAPO filter, Score Centering | Check 1 passes |
| 6 | Asynchronous loop on one GPU (engine and trainer sharing it) | End-to-end RL steps run; check 5 |
| 7 | Move to 4 × 5090 (3 + 1) | Throughput measured; batch size per step chosen |

Milestones 1–6 are built and tested on the current single 5090; milestone 7 needs the 4-GPU machine.

### 3.8 Open questions and risks

- **Score Centering details**: to read from the paper before implementing.
- **Truncated backpropagation** is an approximation. If learning stalls, longer chunks are the first knob.
- **Episodes up to 10,000 steps**: early in training games end quickly; later they may run for hours, which the staleness limit and buffer have to tolerate.
- **Batch size per step**: chosen once throughput is measured; PEAR's 1,024 games per step is far beyond this hardware.
