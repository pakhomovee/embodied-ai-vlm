# craftax-rl: RL design for Qwen3-VL-8B on Craftax (shared doc)

Updated 2026-12-09 Hong Kong time. Since 23:12 the run is the decoupled setup (section 6), resumed from checkpoint v70 at learning rate 2e-6, rollout reuse x2, PPO clip 0.2, rewards from the reward stage. Run rules version `230e74a10b` adds a first-unlock bonus based on achievement dependency depth to the six built-in reward parts (section 4a). DeepSeek scoring covers all games. Section 17 describes the achievement curriculum enabled at the v140 restart. Section 16 records the reasoning-prefill experiments. This is the
design of the current RL run `vl-001` (Qwen3-VL-8B-Thinking), which replaced
Qwen3.5-0.8B (run rl-001). Since the 16:30 version the design was built, tested and run; this update records what was
built, what was measured, what changed, and the problems still open (section 13). The server's public IP is now
`36.103.199.71` (it changed twice today; the machine is the same).

**Nothing here is final.** Every item is the current working choice and can change when measurements or discussion
give a reason. *Estimate* = computed, not measured. *Measured* = from today's runs. *Open* = not decided or not fixed.

Contents: 1 model and training setup, 2 game, prompts and harness, 3 context window, 4 reward mechanism, 4a the rewards in the run, 5 credit assignment and
loss, 6 the streaming batch design, 7 engine, 8 trainer, 9 memory, 10 throughput, 11 disk and checkpoints,
12 teammate's work, 13 known problems and open items, 14 checks that pass, 15 run history, 16 intervention tests and monitoring, 17 achievement scene curriculum.

## 1. Model and training setup

- **Model:** Qwen3-VL-8B-Thinking (`/data/models/Qwen3-VL-8B-Thinking`, bf16). 36 decoder layers, hidden 4096, 32 query
  heads, 8 KV heads of 128 dims, MLP 12288, vocabulary 151,936, interleaved M-RoPE (sections 24/20/20), vision tower of
  27 layers with DeepStack features added to the image tokens after decoder layers 0/1/2. Own implementation in
  `craftax_rl/qwen3vl/model.py`, with the same interface as the Qwen3.5 code so the engine and trainer serve both.
- **Full fine-tuning, ZeRO-Offload style:** fp32 master weights, the fp32 gradient sum and the fp32 AdamW state live
  in CPU RAM (~140 GB measured). The trainer GPU holds only the bf16 compute weights. Vision encoder trained too.
- **Compute precision: bf16** in the engine and the trainer (decided 2026-12-08; FP8 engine weights only later as an
  option). KV bf16 everywhere.
- Rejected for now: bf16 master + stochastic rounding, 8-bit AdamW, sharding, LoRA on a frozen FP8 base.

## 2. Game, prompts and harness

- Standard Craftax-Classic, mobs on. Episodes can end at death or Craftax's 10,000-step limit. With the curriculum enabled, the additional stopping rules in section 17 apply. Frames 288x288
  (81 image tokens).
- **Thinking cap 8,192 tokens** (changed 17:05 from 1,024). At the cap, budget forcing inserts `</think>`; the reply
  after thinking is capped at 20 tokens. Profile `qwen3_vl_engine` in `craftax_rl/models.py`.
- **System prompt** = the user's rules file, then (Qwen3-VL profile only; rl-001 prompts unchanged):
  "Each round you may not think more than 8192 tokens." and a THINKING section (`prompts.THINKING_STYLE`): think in the
  first person as the player; do not mention the rules or hints (e.g. the suggested progression) in the thinking,
  reason as if the ideas are your own. Asking does not enforce it (section 13).
- **Per-round message** shows the RL reward with its non-zero parts labelled, e.g.
  `Reward: -1.10 (game +0.00; thinking hit the 8192-token cap -1.00; action changed nothing -0.10).`
  (`prompts.reward_text`). The system prompt has no reward section (the user asked for the explanation in the user
  prompt).
- Past thinking stays in the context.
- **Measured thinking length:** test games with an 8,192 cap: median 292, mean 443, p99 ~3,060, max 3,909 completion
  tokens. In `vl-001` (with the cap sentence in the system prompt): mean ~1,130, median ~640 so far. Thinking got
  longer; possibly the stated cap invites it (section 13).

## 3. Context: system prompt + last 30 rounds, at most 40,960 tokens, bf16 KV

- Context = system prompt (~700 tokens) + the last 30 full rounds, **and fewer if they would exceed 40,960 tokens**
  (engine `--window-tokens`, added with the 8,192 cap so one game with long thinking cannot outgrow an engine's KV
  pool; was 49,152 until 19:12). Older rounds are evicted from the KV cache, never re-processed; only the system
  prompt's keys are re-rotated to sit just before the first kept round.
- KV: 144 KiB per token. Measured windows in `vl-001` at ~20 rounds: mean 19.6k, max 27.4k tokens (~2.8 / 3.9 GiB).
- The trainer reproduces exactly the same context (`craftax_rl/qwen35/chunked.py`): when it cannot know the next
  round's window yet (game still running), it keeps a superset; the attention mask ignores the extra keys.

## 4. How a round's reward is built

The parts and their values are in section 4a. This section is how they are combined and when they can change.

- In the episode viewer, "return so far" sums native Craftax reward. `steps.jsonl` stores the play-time total as `rl_reward` and each part separately. Since 23:12 the trainer, and the training chart, use the reward stage's total, which also includes the DeepSeek part.
- `runs/vl-001/annotate.json` contains `{"every": 1}`. The rollout reads it when each new game starts. At the 22:49 cutover, six of 24 active games were already selected and the other 18 were enrolled through `thinking/<gid>/enroll-request`. The annotator marks the second queued block, writes an `enrolled` marker, and marks successors before releasing the scored head. It reconstructs earlier turns for novelty and replay evidence. Completed optimizer updates keep their original rewards.
- To verify coverage, check the selected games, then the consumed blocks in `blocks/done/`. A successful annotation has `thinking_done=true` and `thinking_error=null`. After three failed attempts a block can be released with zero thinking reward and an error. The trainer counts these fallbacks in `annotated_blocks`; a genuine scored turn can also earn zero.
- **Changing the reward while the run plays (since 2026-12-08 23:00).** Write `runs/<run>/reward_rules.py` with
  `def rules(ctx)` returning the parts to use for one round (keep, change, drop or add parts; optional `LABELS` names
  new parts in the model's reward line). Format and every `ctx` field: `craftax_rl/reward_rules.py`. The file is
  re-read before every round's reward, so a saved change applies to every round played after it; earlier rounds keep
  theirs. Every version is copied to `runs/<run>/reward_rules/<version>.py` and logged in
  `runs/<run>/reward_rules/history.jsonl`; each round records its version. A file that fails to load leaves the last
  working version in effect. The model sees the reward of the rules in effect at play time (user's choice: it may
  differ from the reward finally trained on, e.g. when the DeepSeek part arrives later).
- **Reward stage** (`craftax_rl/reward_stage.py`, tmux `vlreward`, log `/data/logs/<run>-reward.log`): between the
  rollout and the trainer. For every waiting block (after DeepSeek annotation for annotated blocks) it replays the game
  from its seed and recorded actions to get the exact states, recomputes the built-in parts, adds the DeepSeek part,
  applies the rules version each round was played with (or a replay block's own rules file), and writes
  `blocks/scored/<block>.json`. The trainer trains a block only with a scored file made from its current input and
  uses those rewards (`--require-scored`, default). If the replay disagrees with the record or scoring fails, the
  block keeps its play-time rewards and the scored file says why (`reward_errors` in metrics). ~30 ms per block.
  Live since 23:12 (tmux `vlreward`). There is no `runs/vl-001/reward_rules.py`, so the stage's output is the section 4a parts.

## 4a. The rewards in the run

A round's training reward is the sum of the six built-in parts and, from 00:09 HKT on Dec 9, the first-unlock dependency bonus below. The first five are computed while the game is played and shown to the model in the next message. The DeepSeek part is added later by the reward stage, so the model does not see it in that message; the trainer does.

| Part | When it is non-zero | Value | In the model's message |
|---|---|---|---|
| `reward` | Craftax's own score | +1 the first time each achievement unlocks; +0.1 times the health change | always, labelled "game" |
| `shaping` | inventory progress, `craftax_rl/reward.py` | Phi(after) − Phi(before). Phi = 0.1 min(wood, 3) + 0.1 min(stone, 2) + 0.15 min(coal, 1) + 0.2 min(iron, 1) + 0.3 [wood pickaxe] + 0.4 [stone pickaxe] + 0.8 [iron pickaxe] | labelled "item progress" |
| `penalty` | thinking hit the 8,192-token cap | −1 | labelled "thinking hit the 8192-token cap" |
| `invalid_penalty` | the reply had no legal action (the game runs NOOP) | −0.1 | labelled "no valid action" |
| `no_effect_penalty` | a legal non-NOOP action changed nothing that counts (`env.no_effect`) | −0.1 | labelled "action changed nothing" |
| `thinking` | every game (`runs/vl-001/annotate.json` is `{"every": 1}`) | +0.05 for a newly verified fact in the thinking, −0.10 for a verified false claim, −0.05 when both happen; positive credit capped at +0.50 per game. A failed annotation releases the block with 0 | not shown at play time |

Shaping reads inventory only. Counts above the cap add nothing, so a third stone is 0. Over a whole game the shaping sums to Phi at the end. Consequences of the table: collecting wood below 3 is +0.1; placing a table spends 2 wood and is −0.2; a wooden pickaxe is +0.2 after its wood cost; a stone pickaxe is +0.2; an iron pickaxe is +0.25; a furnace spends 1 stone and is −0.1. Swords and placed stone spend items Phi values, so they lower shaping; Craftax's first-time +1 still applies.

`env.no_effect` is true when a non-NOOP action changed none of: position, facing, sleeping, inventory, achievements, the faced tile; for DO, also when it did not hit a mob or raise food or drink. It is never true for NOOP or while the player is asleep. A blocked move that turns the player counts as an effect. Passive stat decay and plant growth elsewhere do not.

The DeepSeek part (`/data/craftax-rl/deepseek-rewards/README.md`, `craftax_rl/annotate_vl.py`): one call extracts factual claims from the thinking, a second call reviews them, and Craftax checks them against the true state. The viewer shows the quote, the verdict and the evidence under "Why this score?".

**First-unlock dependency bonus (Dec 9).** The live run rules in `runs/vl-001/reward_rules.py` add +0.25 per level of the longest required achievement chain, only on the unlock turn. Levels 0–7 follow the Classic recipes: basic collection, combat and wake-up (0); table and plant placement (1); wooden tools and eating a ripe plant (2); collecting stone or coal (3); placing stone or furnace and making stone tools (4); collecting iron (5); iron tools (6); collecting diamond (7). Applied to new turns by the versioned reward hook. The native achievement count and health reward retain their original meaning.

**Not in the training reward.** The pickaxe reasoning prefix (section 16) inserts text; it is not a reward, and it is paused. The grass-recovery test added no penalty.

**Adding or changing a reward without a restart.** Save `runs/vl-001/reward_rules.py`. `rules(ctx)` receives `ctx.parts` (the six parts above; `thinking` is present only in the reward stage) and returns the parts to train on. Rounds played after the save use it. Example that adds 0.05 the first time the inventory gains a sapling, and leaves every current part in place:

```python
def rules(ctx):
    parts = dict(ctx.parts)
    parts["sapling"] = 0.05 if ctx.inventory_after["sapling"] > ctx.inventory_before["sapling"] else 0.0
    return parts
LABELS = {"sapling": "found a sapling"}
```

## 5. Credit assignment and loss

- **Phase 1 (implemented):** a round's advantage = its own reward; no baseline, no critic. It applies to all tokens the
  model sampled in that round; prompt, image and inserted tokens get no loss.
- **Round-level truncation (implemented, verified):** a round's loss flows only through its own tokens; earlier rounds'
  keys/values are constants. Done with two copies of a chunk's keys in attention (live for the same round, detached
  for later rounds). Exact check in fp32: identical to "earlier rounds without gradients, then this round".
- A block is processed in pieces of whole rounds of at most 4,096 tokens; a piece whose rounds all have zero reward
  runs forward only. Pieces give exactly the same gradient as one chunk (fp32 check).
- Loss = REINFORCE with Score Centering (sampler's top-32 log-probs), no KL or entropy term, normalized by
  the sampled tokens of the whole step. AdamW, weight decay 0.01, grad clip 1.0. Learning rate was 3e-7 through
  checkpoint v40; the first update after that checkpoint uses 1e-5 (2026-12-08). AdamW's stored averages are kept, so
  the step size scales with the learning rate (about 33× larger). At 1e-5 entropy halved in 8 updates (section 13
  item 10), so at 22:20 the run was resumed from checkpoint v50 at **2e-6**; updates 52-58 at 1e-5 were set aside.
- **Rollout reuse (implemented 2026-12-08 21:20, `train_vl --reuse`, default 2):** each batch of 24 blocks is trained
  in 2 passes with an optimizer step (and a weight push to the engines) after each, so a batch advances the version by
  2. Only the last pass extends the games' streams and carries; the earlier pass works on copies (shallow carry copy:
  merging replaces tensors, it never writes into them) and skips each block's trailing pieces without loss and blocks
  with no loss at all. No importance ratio or clipping on the second pass; Score Centering against the sampler's top-32
  is the only off-policy correction. Watch `logp_diff` (last pass) against `logp_diff_first` and the two gradient norms;
  add PPO-style clipping if they grow. Checked by `scripts/test_reuse_vl.py` (section 14).
  Measured (updates 42-50): the second pass adds 59-146 s per batch; skipping no-loss blocks saves little (it processes
  89-99% of the last pass's tokens), because the trailing pieces of most blocks carry loss. `logp_diff` is rising on
  both passes (section 13 item 10).
- **Off-policy correction (since 2026-12-08 23:00, `train_vl --clip 0.2`):** each sampled token's term is weighted by
  ratio = p_trainer / p_sampler and dropped when the ratio has left [0.8, 1.2] in the direction its advantage pushes
  (PPO's clipped objective); with a negative advantage the weight is capped at 3 (dual clip). `trainer_vl.token_terms_ppo`;
  `--clip 0` gives the old loss. Metrics `clip_frac` (last pass) and `clip_frac_first`.
- Phase 2 (discounted reward-to-go) is **not implemented**.

## 6. The streaming batch design

- **24 live games** (changed 19:12 from 32, for RAM; section 9). Each optimizer step takes the next 4-round block from
  every game: 24 blocks = 96 rounds per step.
- Each game's trainer carry (system prompt + window keys/values) stays in CPU RAM between steps; no context is rebuilt.
- Lockstep: a game pauses while more than one of its blocks waits for the trainer, so engines run about one block
  ahead. When a game ends, a new game (new seed) starts in its slot.
- Files: `runs/<run>/blocks/{ready,done,data,orphan}` (block JSON with per-round rewards by part + the engine's token
  record). A block whose game's earlier blocks were lost (trainer restart) goes to `orphan/`. The rollout ends a game
  as soon as one of its blocks appears in `orphan/` and starts a new game in the slot (added 21:20: after the 21:07
  trainer-only restart, 24 such games kept playing unpaused and only new games fed the trainer, so each update waited
  the full 10-minute `--max-wait` for 12 blocks).
- Measured (updates 29-40, before reuse): the trainer worked ~95-130 s per update and then waited ~50 s (up to 276 s)
  for the slowest game's next block; engines were busy ~65% of the time, a quarter of it parking/unparking KV.
  Neither side was saturated: the slowest game of the 24 sets the pace.
- Measured with reuse x2 (updates 42-50): training takes 189-304 s per batch and the trainer no longer waits for games
  (step time = training time), so the trainer sets the pace.
- On resume, `launch_vl.sh` starts the rollout only after every engine reports the checkpoint's weight version (added
  21:45). Before, games started on the base model: staleness ~31-36 versions in updates 42-44, ~4-6 from update 46.
- **Decoupled stages (since 2026-12-08 23:00).** Rollout (engines + `rollout_stream`), reward stage and trainer
  share only files: `blocks/ready/` (block JSON + `blocks/data/` token records), `blocks/scored/` (rewards),
  `blocks/done/` (the JSON as trained, with its rewards). Block records now stay in `blocks/data/` (~0.45 MB each).
- **The trainer trains any trajectory.** A block that starts after the rounds the trainer holds for its game (a trainer
  restart, a game it never saw) is no longer orphaned: the rounds in between are rebuilt forward only from the
  recorded blocks or the game's `rollout.pt` (`records.game_rounds`, `StreamTrainer.rebuild_game`; metrics
  `rebuild_rounds`, `rebuild_s`). Old or other runs' games are queued with `scripts/queue_replay.py --run <run>
  --games g000050 [--rounds a-b] [--rules file.py]`: replay games `rp<n>-<gid>`, scored by the reward stage (with the
  given rules or those recorded at play time), at most `--replay-per-step` (4) per step, corrected by the PPO clip.
  Only a block before the rounds the trainer holds is still orphaned.
- Code: `craftax_rl/rollout_stream.py` (games and blocks), `craftax_rl/reward_stage.py` (rewards),
  `craftax_rl/train_vl.py` (loop), `craftax_rl/trainer_vl.py` (trainer), `craftax_rl/records.py` (cutting token
  records), `scripts/launch_vl.sh` (tmux vleng0-2, vlreward, vltrainer, vlrollout; `SKIP_ENGINES=1` keeps running
  engines).

## 7. Engine (rollout generation)

- Own PyTorch engine (`craftax_rl/engine.py`, shared with Qwen3.5): paged bf16 KV, CUDA graphs, eviction by rounds and
  tokens, budget forcing, reply cap, per-token log-prob + top-32 + weight version recorded. One engine per GPU on
  GPUs 0-2, bf16 weights, **81,856 KV tokens per engine** (measured), up to 16 sessions each.
- Games that do not fit on the GPU are parked in CPU RAM and resumed when they have work. Fixed today: idle games
  (e.g. paused by lockstep) are parked first (the one idle longest), so they cannot keep busy games out; a decoding game
  is preempted mid-turn when all decoding games need a new block at once (that deadlocked before); swaps copy one layer
  at a time (no GPU temporary the size of a game's KV). Checked with a tiny KV pool that forces swaps.
- `/v1/sessions/record` hands over a running game's rounds from a given round (one block) without closing the session.
- Measured in `vl-001` (32 games, early): ~450-490 generated tokens/s per engine at ~11 games decoding together, no
  parking yet; ~1.1 rounds/s (~4,000 rounds/hour) for the three engines.

## 8. Trainer (one GPU, GPU 3)

- **ZeRO-Offload:** a hook on every weight copies its gradient into a pinned CPU buffer (side CUDA stream) as soon as
  backward produces it; a worker thread adds it into the fp32 sum. Measured fix: the add was the bottleneck at 2 GiB/s
  (PyTorch's mixed fp32 += bf16); converting into a preallocated fp32 buffer first runs at ~18 GiB/s (4x trainer
  speedup). A `torch.compile`d add was faster alone but slowed the trainer 3x (probably holds the GIL). The pinned
  buffer is registered with `cudaHostRegister` at its exact size (PyTorch's pinned allocator rounds 17.5 GB to 32 GB).
- **Carry in CPU RAM, streamed per layer** (replaces the 16:30 "whole carry to the GPU" first implementation, which ran
  out of GPU memory): each attention layer copies in only its slice while it runs (and again when backward recomputes
  it); new keys/values are merged in CPU RAM after each piece's backward. Copies to CPU are blocking on purpose
  (non-blocking ones land in PyTorch's pinned cache, which never shrinks; that leak killed the trainer once).
- Loss computed in slices of 512 sampled tokens (full-vocabulary log-probs never for more than 512 tokens at a time).
- Fused CPU AdamW on the fp32 master; new bf16 weights copied to the GPU, then exported to `/dev/shm` and pushed to the
  engines in a background thread (streaming safetensors writer: `safetensors.save_file` builds a full copy in RAM).
- Measured: ~770-840 trained tokens/s on small test blocks (profile); in `vl-001`: 92-160 s of blocks + 7-17 s
  optimizer per step (24 blocks, 53-135k tokens); GPU peak 21.5-24.6 GiB of 31.4; `logp_diff` 0.019-0.021 at lr 3e-7
  (the trainer reproduces the engine's probabilities). At lr 1e-5 with reuse x2 it rose to 0.195 by update 50
  (section 13 item 10).

## 9. Memory (measured)

**Trainer GPU:** weights 16.3 GiB + ~3.2 GiB steady extra; peak 21.5-24.6 GiB with 4,096-token pieces and per-layer
carry streaming (before: up to 29.6 GiB and out-of-memory failures).

**CPU RAM (472 GiB).** Two host out-of-memory kills today (section 15). Trainer process at step 1 ~190 GB, growing
~22 GB per step (293 GB at step 5, 24 games). Known parts:

| Item | GB |
|---|---|
| fp32 master + fp32 gradient sum + AdamW moments | ~140 |
| Pinned gradient buffer (exact) + export copy + add buffer | ~38 |
| Trainer carries: 24 games x 2.8 GB now (20 rounds); up to ~5.6 GB each at the 40,960-token cap | ~69 now, up to ~135 |
| Engines (3 processes, parked KV) | ~50 |
| Weight export in `/dev/shm` (one kept) | ~17 |
| **Unexplained growth** (~12 GB per step at 32 and 24 games) | ~50 by step 5 |

Mitigations deployed at 19:31 (resume from checkpoint): streaming safetensors export (no 17.5 GB copy per step),
glibc `MALLOC_MMAP_THRESHOLD_=1MB` (large freed blocks returned to the system) and `malloc_trim` after every step.
Verified in the 19:32 run: trainer RSS stayed flat at ~201-205 GB from update 26 to v40, once the games' carries had
filled their windows. After the 21:29 restart (all 24 games new) RSS rose 192 -> 227 GB over updates 42-50 (~9 GB per
two-pass update) as the new games' carries fill; it is expected to level off again (watch). The watcher warns below
90 GB available.

## 10. Throughput (measured)

| Quantity | Measured |
|---|---|
| Rollout, 3 engines (32 games, early windows) | ~1.1 rounds/s, ~4,000 rounds/hour |
| One update, 24 games (96 rounds) | ~1.7-2.7 min (92-160 s blocks + 7-17 s optimizer + ~1 s handoff) |
| One update, 32 games (128 rounds) | ~2.3-3 min |
| One batch with reuse x2, 24 games (two updates) | 3.2-6.3 min (111-138 s last pass + 59-146 s first pass + 2 x ~17 s optimizer, 53 s when waiting for a checkpoint) |
| Trainer throughput on real blocks | ~400-1,400 tokens/s (most pieces forward-only; 15-50k of 50-210k tokens carry loss) |
| Weight export + push | in the background, ~10 s |
| Checkpoint | ~3.7 min write in the background every 5 updates; the next optimizer step waits for it |

- The trainer, not the rollout, sets the pace with 3 engines + 1 trainer; engines spend part of the time paused.
- Reward per round fell over the first steps in every run (+0.11 -> +0.01): early rounds of a game have easy
  achievements, so this is not a learning curve; compare per-game returns (section 13).

## 11. Disk and checkpoints

- `/data` 492G, ~178G used. Writes ~315 MB/s (`dd`, direct).
- **Checkpoints every 5 updates** (`train_vl --save-every 5`): `checkpoints/<run>/latest/{data.bin,index.json}` = fp32
  master + bf16 AdamW moments + step (65 GiB), written tensor by tensor in a background thread into `writing/`, renamed
  to `latest/` when complete (up to ~130 GB on disk during a write). A restarted trainer resumes weights and optimizer
  from it (tested round trip); live games and carries are not saved, so a resume starts new games.
- Only the newest checkpoint is kept; each completed write deletes the previous one. Kept by hand:
  `checkpoints/vl-001/keep-v50/` (v50, read-only, do not delete) and `checkpoints/vl-001/abandoned-v56/` (v56 of the
  1e-5 run, set aside at 22:15). v40 and v46 no longer exist.
- Weight exports for the engines: `/dev/shm/craftax_rl/<run>/weights_v<N>.safetensors` (newest only; counts as RAM).

## 12. Teammate's work for reference (`codex/grpo-training`, TEAM_HANDOFF.md)

- Same per-step reward as ours (native Craftax + -1 budget penalty); changes are in credit assignment: turn credit
  (reward-to-go with the other games' same-turn-index average as baseline, synchronous) and block A2C + GAE (small
  CNN critic on 84x84 frames, fresh engine session per action with 8 turns of text history).
- Not adopted as-is: games in a group diverge after a few steps, so a same-turn-index baseline compares unrelated
  states; an image-only critic cannot see which achievements are already unlocked; the text-only history differs
  from our KV-window agent.

## 13. Known problems and open items

**Must fix or confirm soon**
1. **Host RAM growth.** The trainer grew ~12 GB per step beyond what carries explain. The 19:31 mitigations (section 9)
   held it flat at ~201-205 GB once carries were full. Confirm it levels off again after the 21:29 restart (227 GB at
   update 50 and rising while the new games fill their windows).
2. **Carries scale with games x window.** At the 40,960-token cap, 24 games need up to ~135 GB of carries; with the
   optimizer state this leaves ~70 GB headroom (estimate). Options: fewer games, a shorter window, FP8 carries (would
   mismatch the engine's bf16 KV), or carries on disk (too slow at 315 MB/s).
3. **A trainer crash no longer loses the live games (since 23:00):** a restarted trainer rebuilds each game's carry
   from its recorded blocks (forward only) the first time it sees the game again. Cost: one forward over the game's
   history per game; not yet measured on a real restart.
4. **Annotation latency and cost.** The active annotator (`vlannot`) uses six game workers. On game 48, successful four-turn blocks took a median 23 s in the pilot. At the four-game midgame backfill, update 36 spent about 276 s outside training and 100 s training. The trainer normally waits for 24 eligible blocks and can proceed with 12 after 600 s. Steady-state throughput and cost at all-game coverage still need measurement.
   A metered sample of 212 scored turns used 678 API calls, an estimated $0.188 at the then-current off-peak Flash rates (about $0.89 per 1,000 turns at that mix). Historical requests before metering and retries outside the sample are excluded. The extractor saves per-response usage alongside the spatial and HUD label caches as `*.usage.jsonl`.

5. **Thinking got longer** (mean ~1,130 vs 443 in tests) after the 8,192 cap was stated in the system prompt. Watch the
   forced rate and round lengths; longer rounds mean fewer rounds per hour and bigger carries.
6. **First-person / no-hints instruction is not enforced.** Check samples in the viewer; a penalty would need a
   detector.

**Quality and measurement**
7. **Learning signal is hard to see.** Reward per round drifts with game stage. Since 22:35 the viewer's training
   page starts with charts at equal game age (`craftax_rl/performance.py`, `/api/performance/<run>`): a fit
   reward = f(game age) + g(weight version) over every block, g plotted per learning rate with 95% intervals over
   blocks, plus reward by game age per learning rate. The version that played a block is estimated from block and
   update times plus resume pushes listed in `runs/<run>/history.json` (exact for 86% of blocks, within one version
   for 99%, checked against the engine's token versions). Intervals treat blocks of one game as independent, so
   they are somewhat too narrow. Result at 22:35: no measurable improvement over v0-51 (RL reward at equal age
   between -0.044 and +0.031 per round, Craftax reward +0.008 to +0.081, no trend); the abandoned lr 1e-5 versions
   52-59 were worse (-0.053, -0.076). Still needed: matched-seed evaluation of checkpoints.
8. **bf16 gradient noise.** Mathematically equal computations (different chunking) give early-layer weight gradients
   that differ by 30-90% in bf16 (fp32: identical). Unknown whether it matters next to REINFORCE noise; options: fp32
   attention backward, measure the gradient direction agreement across chunkings.
9. Backward is skipped only for whole pieces whose rounds all have zero reward; zero-reward rounds inside a trained
   piece still go through backward.
10. **Sampler vs trainer log-prob gap is rising (open).** `logp_diff` (mean |engine log-prob - trainer log-prob| on
    sampled tokens) was 0.019-0.021 at lr 3e-7. Since lr 1e-5 and reuse x2 (measured, last pass / first pass):

    | Update | `logp_diff` | first pass | grad norm (last / first) | entropy | tokens | staleness |
    |---|---|---|---|---|---|---|
    | 42 | 0.023 | 0.021 | 0.19 / 0.14 | 0.96 | 155,625 | 36 |
    | 44 | 0.049 | 0.032 | 0.20 / 0.57 | 0.83 | 98,703 | 31 |
    | 46 | 0.097 | 0.065 | 0.60 / 0.15 | 0.85 | 79,031 | 5.8 |
    | 48 | 0.138 | 0.093 | 0.22 / 0.23 | 0.81 | 56,414 | 4.0 |
    | 50 | 0.195 | 0.132 | 0.20 / 0.35 | 0.72 | 46,256 | 3.8 |
    | 52 | 0.194 | 0.124 | 0.24 / 0.26 | 0.68 | 46,500 | 3.7 |
    | 54 | 0.270 | 0.170 | 0.16 / 0.17 | 0.60 | 36,106 | 3.6 |
    | 56 | 0.236 | 0.138 | 0.10 / 0.12 | 0.53 | 36,661 | 3.6 |

    It grew ~10x by update 50 and has stayed at ~0.19-0.27 since. Entropy keeps falling (1.03-1.33 at lr 3e-7 in
    updates 28-40, 0.53 at update 56). The fall in batch tokens is mostly game age, not shorter thinking: update 42
    held the long first rounds of new games (1,300 sampled tokens per round); by update 54 it is back to ~230, the
    same as updates 30-40 (142-313). Cause of the gap not established. Candidates: the policy moves a lot per update at lr 1e-5 (the gap measures that
    move over ~4 versions); carries computed with older weights (accepted so far); the second pass trains on data
    that is already one update old with no clipping. Options: lower the learning rate (e.g. 3e-6), PPO-style clipping
    or importance ratios for the second pass, reuse x1. Not decided.
11. Engine parking and preemption are tested on small cases only; measure swap counts and time under full windows.

**Throughput levers (not done)**
12. CPU AdamW (7-17 s per step) and checkpoint waits (up to ~1 min every 5 updates) could overlap with the next step.
13. Rebalance GPUs (e.g. 2 engines + 2 trainers) once the trainer is clearly the bottleneck; needs a two-GPU trainer
    (not built). Measured with reuse x2: 304 s of training for update 42 (156k tokens, mostly first blocks of new
    games) and 237 s for update 44 (99k tokens, reuse pass 88 s), with no wait for games, so the run is now
    trainer-limited. Fewer engines would make the slowest game slower (more games per engine, more KV parking).
14. `torch.compile` of layer pieces and larger attention tiles (planned earlier, not done).
15. Phase 2 (discounted reward-to-go) is not implemented.

**Infrastructure**
16. GPU 3 fell off the PCIe bus once today (Xid 79) under load and needed a restart from the provider console; report to
    the provider if it recurs.
17. Shared-machine contention: parallel GPU jobs share the CPU and distort trainer timings.

## 14. Checks that pass (scripts/)

- `test_qwen3vl_model.py`: our bf16 model vs Hugging Face (fp32 reference on CPU): generated-token KL 0.00045 for both.
- `test_engine_vl.py`: engine vs a slow fp32 reference with eviction, DeepStack, budget forcing, reply cap
  (|dlogp| ~0.015-0.019); trainer forward vs engine; `--window-tokens` (token eviction) and `--kv-tokens` (forced
  parking and preemption).
- `test_truncation_vl.py --fp32-layers 4`: round-level truncation exact.
- `profile_trainer_vl.py --fp32-layers 4 --chunk-tokens ...`: pieces exact; also the trainer profiler.
- `test_checkpoint_vl.py`: checkpoint round trip. `test_reward.py`: shaping table and no-effect rule.
- `test_reuse_vl.py` (2 fp32 layers, learning rate 0): a non-final pass leaves every game unchanged; its gradient equals
  the final pass's; reuse gives the same gradient and carries as a single pass.
- `test_records.py`: rounds cut from finished games' `rollout.pt` equal the engine's block records field for field
  (336 blocks).
- `test_reward_stage.py`: with no rules the reward stage reproduces the rewards of all 1,404 trained blocks (156 with
  the DeepSeek part) from a replay of the games; rules override; hot reload, broken file, removal.
- `test_play_rules.py`: a real Craftax game with a scripted player while the rules file changes, breaks and is
  removed: each round uses the file of its moment, and the reward stage reproduces every play-time reward.
- `test_scan_vl.py`: the trainer waits for matching scored files, rebuilds games it did not follow, orphans only
  blocks before what it holds.
- `test_rebuild_vl.py`: PPO-clipped terms (ratio 1 = old loss; clipped tokens dropped); on 2 fp32 layers, a game
  rebuilt forward only from its recorded rounds gives the same gradient and carry as one trained block by block.
- DeepSeek pipeline: its 19 offline tests pass; its state replay accepts our games.

## 15. Run history (2026-12-08)

| Start | Run | Outcome |
|---|---|---|
| 16:52 | `vl-smoke` (4 games, 12 rounds) | loop works end to end; trainer ~150-230 tok/s before the CPU-add fix |
| 17:27 | `vl-001` (old prompt) | 1 step; restarted for the new system prompt (`vl-001-oldprompt`) |
| 17:43 | `vl-001` | 5 steps; host OOM at 18:05 (pinned-memory leak) (`vl-001-oom1`) |
| 18:16 | `vl-001` | GPU OOM in 22 of 32 blocks; stopped (`vl-001-oom2`) |
| 18:22 | `vl-001` | 1 clean step; stopped for per-layer carry streaming (`vl-001-stopped3`) |
| 18:36 | `vl-001` | 5 steps; host OOM at 19:00 during the first checkpoint write (`vl-001-oom3`) |
| 19:12 | `vl-001` (24 games) | 5 steps, checkpoint v5 written; stopped at 19:31 because RAM kept growing |
| 19:32 | `vl-001`, resumed from checkpoint v5 | 35 clean updates to v40 at lr 3e-7; RAM flat at ~201-205 GB trainer RSS from update 26 on; DeepSeek annotation (every 4th game) from 20:05 |
| 21:07 | `vl-001`, trainer only, from v40 at lr 1e-5 | 1 update; the 24 live games kept playing with no trainer carry, so their blocks were discarded and they never paused (fixed, section 6) |
| 21:26 | `vl-001`, whole stack from v40, lr 1e-5, rollout reuse x2 | update 41 of the 21:07 trainer discarded (`metrics.discarded.jsonl`); 48 leftover games marked stopped. Games started before the engines had v40, so their first rounds came from the base model (staleness ~36 in updates 42-44); `launch_vl.sh` now waits for the checkpoint version before starting games. Updates 42-50 clean (0 errors), checkpoint v46 written; `logp_diff` rising (section 13 item 10) |
| 22:15 | `vl-001`, whole stack from checkpoint v50, lr 2e-6, reuse x2 | the 1e-5 run's updates 52-58 moved to `runs/vl-001/metrics.lr1e-5-after-v50.jsonl`, its checkpoint to `abandoned-v56/`; 24 games marked stopped. The pickaxe-reasoning experiment was kept off (`runs/vl-001/pickaxe-reasoning.enabled` renamed to `.paused`). Trainer up in 216 s; the rollout waited for the engines to serve v50 |
| 21:45 | (code only) | The 21:20-21:28 uploads of `rollout_stream.py` and `viewer.html` had overwritten another session's edits (pickaxe-prefill pilot switch; DeepSeek "Why this score?" panel); both merged and restored. The pilot was off (`runs/vl-001/pickaxe-prefill.enabled` absent), so no game was affected |
| 22:49 | `vl-001`, DeepSeek expanded from one in four games to all games | All 24 active games had blocks marked for annotation. New games are selected at startup. The final pre-cutover update had six annotated blocks out of 24. |
| 22:59 | first switch to the decoupled setup, from v70 | GPU check rejected the new code (the rebuild matched; the test's carry limit was too tight). Old code restored and relaunched from v70. The 24 games of the 22:15 run were closed with their records saved. No training update was discarded |
| 23:12 | decoupled setup live, from checkpoint v70, lr 2e-6, reuse x2, clip 0.2 | the two updates after v70 (steps 72 and 74) moved to `metrics.discarded.jsonl`; those games closed with records saved. Reward stage on (`vlreward`); the trainer waits for `blocks/scored/`. No `reward_rules.py`, so the reward is the six parts in section 4a. Engines kept running and were pushed back to v70 before new games started |

## 16. Intervention tests and monitoring

### DeepSeek evidence in the live viewer

Open `http://127.0.0.1:8770/#vl-001` through the viewer tunnel. Select a scored action and expand **Why this score?** to see the quoted claim, verifier verdict, state evidence, and bonus reason. The viewer shows bonus, penalty and net separately, and distinguishes a scored zero from an unscored turn. In game 48, step 0 earned +0.05 for seeing trees (four visible tiles). Step 5 incurred -0.10 for asserting water was visible (zero water tiles).

Game 52 exposed a long-thought failure: its 32,761-character first thought produced repeated truncated review responses. The extractor now splits long thoughts into paragraph groups and reviews up to 16 claims per request with the full thought available. Game 52 then produced scores for its first 28 turns and a successfully scored training block. The 19 offline scorer tests passed.

### Wooden pickaxe reasoning prefill — implemented, paused

The prompt names the crafting action. A table costs two wood; a wooden pickaxe costs one more wood and requires a table in one of the eight adjacent tiles. In a post-restart sample of 39 games and 4,428 turns, the model tried crafting 53 times without both prerequisites. Across 154 eligible turns it chose `DO` 115 times and never chose `MAKE_WOOD_PICKAXE`. Game 76 later crafted one unaided at step 22.

The pilot supplies a short first-person thought about having wood, standing by a table, and crafting having its own action. It omits the action name. The harness checks the simulator state and supplies the thought at most once per assigned game, before the first pickaxe and while awake. The engine appends it after the assistant's opening thinking marker. The rollout records `reasoning_prefill` separately from generated `thinking`. Prefix tokens have `sampled=false`, so only the sampled continuation and action contribute policy-loss terms. See `craftax_rl/pickaxe_prefill.py`, `env.py`, `agent.py`, and `engine.py`.

At frozen v40 and the normal thinking budget, the assisted model chose the pickaxe in 3/3 saved eligible states (games 25, 33 and 48), versus 0/3 controls. The paired replays used the original frame and feedback with fresh context. An episode-path test from game 48 step 85 actually crafted the tool (+1 native, +1.2 with shaping). These tests establish assisted action selection; independent learning remains unmeasured. The run's `pickaxe-reasoning.enabled.paused` file records the pause. The launch-time `pickaxe-prefill.enabled` flag is also absent. The 125 training games inspected through 22:37 contained zero supplied prefixes.

### Grass recovery — offline experiment only

`scripts/eval_grass_recovery.py` tested a one-time thought asking the agent to check its facing direction and the tree's position after `DO` hit grass during a wood-gathering attempt. Six saved states each had a simulator-verified route to wood within three actions. Frozen v51, greedy decoding, 96 thinking tokens per action, fresh context starting with the recorded feedback: **0/6 assisted and 0/6 unassisted replays gained wood within three actions**. The original recordings succeeded in 1/6. This small, short-budget test did not support enabling the intervention. Grass can legitimately yield saplings, so this experiment introduced no grass-specific penalty.

### Two-wood planning prefill at frozen v99 (offline, Dec 9)

The paired replay in `scripts/eval_pickaxe_planning.py` starts with the recorded frame and feedback, fresh context, greedy decoding and up to 96 thinking tokens per decision. The assisted arm supplies “I have two wood. A table would use both. If I collect one more wood first, I can place the table and still have enough to craft a wooden pickaxe beside it.” Both arms see identical input before that prefix.

In six games immediately after collecting a second wood (174, 168, 166, 165, 153, 151), all six controls spent both wood on a table immediately. All six assisted games moved instead. A simulator route to a third wood within three actions existed in two of the six initial states. In a separate one-action test (`CRAFTAX_PLANNING_CASES=facing_tree`), each of four starting states had two wood, no table placed and an unobstructed tree directly ahead. The simulator verified that DO would collect a third wood in every case. Controls collected it in games 168, 108 and 104; the assisted run chose LEFT in all four, including game 165. Live prefilling stays paused.

The first live dependency-bonus example was game 168, step 78, PLACE_TABLE. Native +1.00, inventory shaping −0.20 and dependency bonus +0.25 were visible at play time (+1.05); DeepSeek −0.10 brought the scored training reward to +0.95.

### Why first pickaxes are rare in the recorded run

The Dec 9 00:34 HKT snapshot covered 10,751 decisions across 176 games with action records, including 119 interrupted by rollout restarts, 33 deaths and 24 running. Of those games, 118 collected wood, 57 placed a table, 13 reached a simulator-verified first-pickaxe opportunity and 3 crafted one. Across all placements, 60 of 63 used the final two wood. In 99 unsuccessful first-pickaxe attempts, 52 had an adjacent table but no wood, 22 had wood but no adjacent table, and 25 lacked both. During 240 genuinely craftable turns the agent chose DO 135 times, movement 52, PLACE_STONE 44, the correct recipe 3, and other actions 6. Games 31 and 54 accounted for 143 eligible turns.

The recorded reasoning mentioned the exact action identifier on all three successful turns and none of the 237 missed ones. Game 48 step 72 tried the recipe immediately after spending its last wood; at step 85, now with one wood beside the table, it wanted to craft and chose DO on grass. Game 33 step 106 described crafting a tool and emitted PLACE_STONE. Game 168 step 78 described multiple moves and a third wood it had not collected, then used its actual two wood on a table. Game 76 step 22 recognized the already-placed table and issued the correct recipe. These are examples of what the model wrote, not causal attributions about its internal decision process.

Across the snapshot 4,500 turns were flagged no effect. 1,896 were unsuccessful interactions with grass, consuming 473,966 completion tokens. Of these, 1,582 mentioned “wood” or “tree”; some also mentioned saplings. Game 47 had 53 consecutive ineffective grass interactions, and game 162 had 21. The shipped prompt lists craft actions and a progression but omits exact wood costs. The immediate round reward (section 5) credits successful placement even if it spends the final wood, and gives a future pickaxe bonus only to the actual unlock turn.

A follow-up at engine version 114 paired the first verified craftable state of the six most recent eligible games (105, 98, 76, 54, 49, 48) with fresh context, temperature 0.01 and the normal 8,192-token thinking budget. The crafting-specific prefill from section 16 prompted MAKE_WOOD_PICKAXE in 6/6; controls chose PLACE_TABLE five times and PLACE_PLANT once. In five pairs all requests both started and ended on v114 (5/5 vs 0/5); the assisted response for game 49 spanned v114 to v115. An initial zero-temperature engine trial was discarded because the engine divides its logits by temperature. The result measures assisted action selection on saved states; transfer to unassisted live games is still unmeasured.

The two-wood v99 replay ended with 0/6 third wood before table placement within three actions in either arm. A trial stopped early if it had spent its wood on the table or if a simulator probe proved no remaining action could reach three wood. The thought delayed table placement without improving acquisition.

### Game 162 recovery, DeepSeek coverage and retrospective stopping rules

Game 162 recovered after the 00:34 snapshot and crafted the run's fourth recorded wooden pickaxe unaided. Its first wood came at step 27; steps 40–60 were 21 consecutive ineffective grass interactions. It collected wood at 91 and 93, placed the table at 94 and issued MAKE_WOOD_PICKAXE at 95. At step 95 the simulator recorded wood −1 and wood pickaxe +1. The native unlock, shaping and dependency bonus were +1.00, +0.20 and +0.50. DeepSeek contributed zero.

In its first 96 scored turns, game 162 received seven DeepSeek bonuses and one penalty. Step 17 received −0.10 for saying a sapling remained in inventory when the HUD showed zero. In the 21-turn grass loop DeepSeek issued no penalties, 19 zeroes and two +0.05 bonuses for correct observations of food and drink. The environment-side no-effect term still charged −0.10 per turn. Across 4,894 scored actions, DeepSeek penalized 519 and awarded bonuses on 395 (some turns received both). It penalized 56 of 678 ineffective grass actions. These figures measure factual checks and do not estimate a causal effect on learning.

At 00:44 HKT we scanned logged trajectories for the first time a candidate cutoff would have fired. With 32 consecutive turns without an achievement, 75 games would have been flagged and 39 had a later observed achievement, including game 162's pickaxe. After 64 such turns, 11/29 flagged games still progressed. After 12 consecutive simulator no-effect turns, 4/18 flagged games later progressed, including 162. For 24 no-effect turns it was 1/12, and for 48 it was 0/10. The 48-turn rule would have removed 562 recorded subsequent turns. Four of those ten trajectories ended in rollout restarts, limiting follow-up. No live cutoff was enabled.

## 17. Achievement scene curriculum (Dec 9)

At 01:32 HKT on Dec 9 the workers restarted from the fully written v140 checkpoint. The restart closed 24 active ordinary games. The DeepSeek annotator stayed up, and the viewer restarted with scene labels. The rollout manager checks the engine capability and the PID markers of the new trainer and reward worker before opening curriculum games.

**Starts and archive.** At each new episode 50% of starts are ordinary. Other starts sample an achievement, a source game, then a witnessed opportunity and a distance before it. Every genuine first unlock in an ordinary game is a witness. Independent action probes also discover unlocks missed by the policy by stepping a copy of the exact state and RNG. An observed action prefix followed by the probe proves a path of at most 20 actions. Default distance weights for 1, 2–5 and 6–20 actions are 0.50, 0.30 and 0.20, renormalized over available bands. Per-target coefficients multiply a difficulty weight with a 0.1 exploration floor. Difficulty uses smoothed failure rates in the latest 32 completed ordinary source games and up to 32 completed branches per target; when branch data exists these rates are averaged. A deterministic seed split excludes about one fifth of source seeds from the archive sampler. Practice targets have to have an actual or simulator-verified witness. Before game 209 the practice target was hidden. From game 209 the first new user message names the target as described below. The witness action stays private.

**State, context and endings.** Branches replay their seed and the actions preceding the selected start, check the regenerated frame, HUD and locked target, and prefill the past observation and reply window. Archived raw token IDs and images are preferred; for older games with pruned records the retained transcript and frames are re-encoded. All context tokens have sampled=false. The trainer rebuilds that context forward only. Fresh actions have their own game ID and ordinary policy loss. Branches end on target acquisition, natural termination or the 20th fresh action. A success on action 20 counts. Fresh games truncate after 40 consecutive actions without a new achievement, first tile visit, new resource high (wood up to 3, stone or saplings up to 2, coal/iron/diamond up to 1), or first pickaxe-craftable state. Truncation adds zero reward. On 178 recorded games the one-tile version would have stopped 21 games, removed 1,318 recorded later turns and lost five later achievement-bearing games. It retained every recorded first pickaxe, including game 162.

**Reward and replay.** The original unprompted branches earned native +1 for the target, with its dependency-depth bonus removed. Inventory shaping, health changes and DeepSeek also applied to those historical branches. The target-only rule below supersedes this for prompted practice scenes. No inherited achievement is awarded. Branch advantages are discounted sums of the new scored rewards with gamma 0.97, including across four-round blocks. Immediate rewards stay in the logs. The scorer publishes the earliest trainable block after the whole branch has scores. Ordinary-game advantages remain immediate. Disabling scenes for new starts uses fresh=1; changing gamma to zero tests immediate advantages in branches.

**Verification and comparison.** `scripts/scene_curriculum.py runs/vl-001 {discover,index,audit,report}` builds the archive and reports outcomes. The rollout adds future ordinary-game witnesses automatically. The report separates prior ordinary games, curriculum ordinary games and each branch target. For a held-out evaluation use `scripts/scene_curriculum.py runs/vl-001 eval --seeds 100 --endpoint ...` with the harness Python and a frozen checkpoint on a dedicated engine; evaluation seeds start at 2^31, outside the rollout seed range, and write no training blocks. For causal comparison keep checkpoint and training-token budget matched across ordinary-only, mixed starts with gamma zero and mixed starts with gamma 0.97. Evaluate unaided crafts per 100 fresh games.

Real Craftax replay checks passed for successful five- and twenty-action scenes, the twenty-action limit, and the forty-action fresh cutoff. The reward and DeepSeek replay verifier reproduced the scene frames and simulator state. CPU tests verified token masking and trainer admission with raw and re-encoded history. Backup and source hashes are in `backup/craftax-scene-MTEKQ60M/`.

The missed-opportunity pass now evaluates all 17 legal actions at each recorded decision, including movement, sleep and NOOP, using the same pre-action state and next-transition RNG. It compares all 22 simulator achievement flags, checks the recorded action against the actual unlocks, and stores the alternative action for a still-locked target. Consecutive turns with the same opportunity are grouped; leaving and returning can add another start. This is exhaustive at one step. Longer witnesses use the recorded action prefix followed by an actual or alternative unlock, up to 20 actions in total. The vectorized test matched individual simulator steps for all 17 actions and 22 flags at 12 game-162 states. The viewer identifies practice targets and source steps and counts only newly earned achievements in branch summaries.

The GitHub branch carries the three active configuration files under `configs/vl-001/`. On the VM the workers read them from `runs/vl-001/`. DeepSeek credentials are provisioned separately. Checkpoints, recordings and per-game score logs stay on the VM.

### Live checks after the v140 restart

The first 24 starts split into 12 fresh games and 12 practice scenes. Two of those scenes reached their target, nine ended at the 20-action cap and one ended in death. Game 196 defeated a zombie after two actions. Its immediate rewards were −0.10 and +1.00, yielding discounted advantages of +0.87 and +1.00. Game 205 practiced the wooden pickaxe from game 162, step 95, and reached the cap without crafting one. These outcomes describe the first batch of scenes. They do not measure transfer to fresh games.

Game 205 began with 30 archived observation/reply rounds, including 30 frames and 10,940 tokens. Games 185, 187 and 196 also restored 30 rounds. The saved context records had zero sampled tokens in all four cases. For older source episodes whose token records have been pruned, the system re-encodes the logged conversation and frames. At the genuine starting state of a source game, step zero has no prior turns.

After the initial cohort, the practice weight of `WAKE_UP` was set to zero in the live configuration. New starts read this file before selecting a target. Discovery still checks all 22 achievements, and ordinary games still receive their standard rewards. The viewer shows the target above the frame, the verified distance from the sampled state, whether the source was a recorded unlock or missed opportunity when archived evidence is available, and a link that opens the source game at that step.

At 01:38 HKT, `/data` had 93.9 GiB available. The latest full checkpoint was v140 and its payload was 65.3 GiB. Staging one more of the same size would leave about 28.6 GiB free before rotation, assuming other usage stays steady. No checkpoint cleanup was needed. Preserve the latest complete checkpoint and the explicitly retained v50 snapshot. The separate abandoned v56 experiment occupies another 65.3 GiB and is the candidate to review if more space is needed.

### Overnight operation

The overnight run uses the mixed achievement curriculum, with ordinary games unaided. From game 209 practice scenes receive a goal in the user message. The trainer restarted from v140 at 01:46 HKT to load the disk guard and an eight-thread CPU setting. Engines, rollout slots and annotation continued through that trainer-only restart. The first update has to reconstruct interrupted games' attention caches from their stored rounds. For the CPU gather and concatenate used in that rebuild, a representative tensor took 72 ms with 56 threads and 2.9 ms with eight on this VM.

Before each save the trainer checks for space for the exact serialized tensor payload plus a 12 GiB reserve. It preallocates the payload, writes and syncs the data and index, then atomically exchanges the completed directory with the current checkpoint on Linux. Only after publication does it recycle the displaced generation. If space is insufficient or allocation fails, the trainer logs a skipped save and keeps the existing checkpoint. The next scheduled save retries. Tests on the data volume exercised successful rotation, a simulated low-space condition and an injected allocation failure. The protected checkpoint remained byte-identical across both failures.

At 01:47 HKT the run directory occupied 1.4 GiB. Files still present that had changed in the previous seven hours totaled 1.35 GiB, including 0.20 GiB in the last hour. These are retained sizes, not a guarantee of future growth. From 01:48 to approximately 08:48 HKT, the independent `vlwatch` tmux session appends a five-minute disk, checkpoint and optimizer sample to `runs/vl-001/overnight-status.jsonl`. Ending the watcher leaves training running.

At 01:50 HKT all 76 new blocks had completed DeepSeek annotation with zero annotation errors. The pre-restart queue also held 50 scored blocks. Taking them strictly by age would have made the first batch reconstruct 2,652 past turns from 24 interrupted games. Those 50 blocks were retained and marked as replay. The trainer reserves at most one slot per update for replay while draining this backlog. Its minimum and target batch sizes count only the blocks eligible after applying that limit. The final trainer launch with these settings was at 01:51 HKT, still from v140. Rollout and annotation continued during the trainer configuration changes.

At 01:57 HKT all three engines served v142. The first completed optimizer batch after the cutover used 24 DeepSeek-annotated blocks and 91 fresh decisions, including 43 decisions from 12 practice scenes, 11 ordinary starts and one interrupted-game block. The trainer rebuilt 446 history rounds in 85 s, trained on 15,968 sampled tokens in its final pass and reported zero failed blocks and zero reward errors. Mean scored reward was +0.044 per decision. This verifies training on scene data. The effect on unaided achievement rates still requires more ordinary games.

### Goal instruction after restored history (Dec 9, 02:01 HKT)

Starting at game 209, each new practice scene gets one short user instruction naming its sampled achievement. For example, a wooden sword scene receives “In this scene, try to craft a wooden sword.” The wording covers all 22 simulator achievements. The existing target weights, 50% ordinary-start probability and stopping rules still apply. The subsequent target-only reward change is described below. In particular, wake-up has zero practice weight. Ordinary games receive the original game prompt.

The rollout replays the source seed and prior actions and checks the regenerated frame, inventory, stats and locked target at the chosen step. The inference engine restores the source system message and its retained window of observation/reply rounds. After the engine acknowledges the number of restored rounds, the rollout appends the goal to the source step's original feedback in the first new user turn. In model-token order this is the restored conversation, current feedback text, goal sentence, current frame tokens, assistant generation prompt, then the model's sampled reply. Later turns use the usual feedback. The prompt gives no recipe or witness action. Episode metadata records the sentence in `scene_instruction`, and the first turn in the viewer shows the text actually sent.

The rollout process restarted once for this change. Fourteen in-flight ordinary games closed at the switch. Previously published blocks remained queued. The three inference engines, trainer, reward worker and DeepSeek annotator continued running.

**Live verification.** The saved inference records for games 209, 211, 215 and 216 matched the source system prompt and every retained history round's frame and token IDs, using original tokens when available and the logged conversation when re-encoding was required. Their history lengths were 30, 30, 9 and 30 rounds. Each first decision started exactly where its history ended. Its token IDs matched the original feedback plus the expected instruction and current frame; the loss mask excluded all history and prompt tokens. Two ordinary games had no instruction. Source game 98, step 9, provides a short example in game 215: nine archived rounds precede the wooden-sword goal. Simulator regression checks passed for successful five- and twenty-action scenes, the twenty-action scene cap and the forty-action fresh cutoff. The value of the instruction for unaided play remains an evaluation question.

### Target-only rewards for prompted practice (Dec 9, 02:05 HKT)

A prompted practice scene earns exactly +1 on the fresh action that first unlocks its named target. Every other action earns zero, including an action that unlocks a different achievement. Before game 260 a scene that never reached its target had total RL reward zero. From game 260 a genuine terminal failure earns the one-time penalty described below. Health, inventory, dependency-depth bonuses, no-effect and invalid-action penalties, and DeepSeek annotations contribute zero to this objective. Ordinary games retain their existing rewards. Replayed history is masked and earns nothing.

Rollout records the `scene_goal` reward part. The reward worker independently reconstructs simulator state before and after each action and checks that the target unlock agrees with the action log. The trainer still uses gamma 0.97 to assign credit backwards within a successful scene: with immediate rewards [0, 1], the training advantages are [0.97, 1]. Under the initial target-only policy, all advantages in an unsuccessful scene were zero. The viewer reports goal reward separately from native game return; DeepSeek evidence remains available as a diagnostic.

The first nine prompted games had already played with the earlier feedback. At the scorer switch none of their blocks had been consumed in the trainer's done queue. Two previously published scores were withdrawn for recomputation; queued prompted data now uses the target-only scorer. Historical feedback remains as recorded. Starting with the rollout generation launched at game 233, both play-time feedback and replay scoring use target-only rewards. This switch restarted rollout, annotation and reward workers; the rollout restart closed 15 ordinary games. All practice games from the previous generation had already finished. Trainer and engine processes continued.

The real Craftax replay test completed both a five-action and a twenty-action successful branch, plus a twenty-action unsuccessful branch. It injected a DeepSeek penalty into each scored action and verified the exact target-only reward and discounted advantage vectors. The ordinary forty-action cutoff test retained the ordinary scoring path. In live game 246 the target was a wooden sword: the agent earned zero on its first action and +1 when it crafted the sword on its second. The first 39 audited decisions from the new generation matched the target-only rule exactly.

### Post-restart pipeline and archive audit (Dec 9, 02:08–02:19 HKT)

The rollout generation starting at game 233 opened 24 slots. The trainer's ready queue still included published data from earlier rollout generations. From 02:08 to 02:17 the ready queue went from 219 to 126 blocks while the trainer's done count rose from 2,412 to 2,508. Updates 148, 150, 152 and 154 each used 24 annotated blocks with zero failed blocks and zero reward errors. The first target-only block from game 244 reached the done queue at v152 with four zeros for both reward and advantage. By 02:17 the current generation had published 73 blocks; all 73 had completed DeepSeek annotation and reward scoring, with zero annotation fallbacks. Five had already been consumed. Checkpoint v150 completed its atomic rotation and free space returned to about 94 GiB.

The episode counter can pause even when the trainer is advancing. There are 24 rollout slots, four actions per block, and a lead of one waiting block: after submitting a second outstanding block an ordinary game waits until one is consumed. In this generation all 11 ordinary games initially reached eight actions at that boundary. The 13 short scenes had already finished playing; each slot waits for its own published blocks to leave the ready queue before drawing a new start. Reward scoring itself can also wait for a scene's final annotation so it can discount across the entire scene. The preserved restart backlog extended these waits. A useful live check is whether the same game advances, a ready block reaches done, or the next-game counter increases across updates.

The archive is updated during ordinary games as four-action blocks containing new evidence are published. At 02:08 seven ordinary games from this generation had contributed five missed opportunities and seven recorded unlocks. At 02:17 the eighth game, 250, added a missed wood opportunity at step 9. Across all 40 ordinary curriculum games checked, the archive contained every logged unlock and missed opportunity at that snapshot. In a separate read-only draw using the production sampler and live configuration, game 237 step 6 was chosen for COLLECT_SAPLING. Replay using its original rendering profile matched its saved frame, HUD and inventory. From the same state and RNG the recorded DOWN missed the achievement; the alternative DO unlocked it. This diagnostic did not enqueue a training episode or alter sampling state.

At 02:19 HKT update 156 finished with 24 annotated blocks, zero failed blocks and zero reward errors. Slots 13, 3 and 21 then replaced completed games 246, 236 and 254 with games 257, 258 and 259, respectively. Their new targets were collecting stone, placing a table and crafting a wooden pickaxe. The ready queue had fallen to 105 blocks. The current generation had 21 consumed blocks, and its archive now held seven missed opportunities and eight observed unlocks. The handoff recovered through ordinary queue processing; this audit required no worker restart or queue edits.

### Terminal failure reward for practice scenes (Dec 9, 02:23 HKT)

From game 260 onward in `vl-001`, a prompted practice scene earns +1 for acquiring its named achievement, or −0.25 on its final action if it started with at least 5 HP and dies, reaches the native environment time limit, or uses its 20 actions without acquiring the target. Earlier actions have zero immediate reward. Success on action 20, or on an action that also ends the game, earns +1. Restart, context exhaustion, administrative cutoff, missing final block and partial replay have no failure penalty. Ordinary games retain their existing rewards, and DeepSeek remains diagnostic for practice scenes.

The reward worker applies `scene_failure` only after confirming a final block, finished episode metadata, matching final step, an eligible end reason and a target still locked in the replayed state. The live configuration records `failure_penalty_from_game: 260` in `runs/vl-001/curriculum.json`. This lower bound applies to the source game's ID when replaying. Historical games retain their previous scores. At deployment only the scorer and viewer restarted. All rollout slots, model engines, DeepSeek annotation and the trainer stayed up.

The penalty is applied during scoring after the last action. The episode viewer shows the terminal training reward once scored. The goal reward in the rollout log still measures target acquisition (0 or +1). The trainer discounts the scored outcome backwards across block boundaries at gamma 0.97. For example, the last two training advantages on a failed scene are −0.2425 and −0.25. The cumulative immediate training return for that penalized scene is −0.25.

The penalty magnitude is an initial experiment. Previously an unsuccessful scene supplied no policy gradient through its all-zero advantages. The smaller failure magnitude gives that trajectory a negative signal while keeping the positive outcome four times larger. Compare prompted success and unaided ordinary-game achievements across versions to measure any benefit.

Real Craftax replay checks on the VM passed for success on actions 5 and 20, a 20-action failure with one penalty, an interrupted partial block, discounted advantages across blocks and a 40-action ordinary cutoff. Before the starting-health exemption, an isolated replay of game 258's recorded death produced −0.25. The same transition marked as a worker interruption or context exhaustion produced 0, and a final block arriving ahead of its episode metadata waited. The original game 258 is below the live activation boundary.

### Starting-health exemption for practice failures (Dec 9, 02:26 HKT)

The reward worker takes starting HP from the HUD recorded immediately before the first fresh action of the sampled scene (`steps.jsonl`, row zero, `stats.health`). At 0–4 starting HP, genuine failure earns 0 on the final action and all discounted advantages are zero. At 5 or more starting HP, genuine failure earns −0.25 once, even if health dropped below 5 later. Success earns +1 at any starting HP. The same game-ID activation boundary, interruption exclusions and ordinary-game rewards apply.

An isolated simulator replay verified a 2-HP timeout (game 233) and a 1-HP death (game 258) at zero, a 9-HP timeout (game 209) at −0.25, and a 9-HP success (game 211) at +1. The scorer regression varied the starting HUD between 4 and 5 while holding the final transitions fixed. Successes at both HP values earned +1; only the 5-HP failure earned −0.25. Multi-block replay, 20-action success and timeout, and the 40-action ordinary cutoff passed on the VM. These replay checks used an isolated configuration enabling penalties on the historical test games. At deployment there were no already-scored low-start failures from the live penalty cohort requiring correction. Only the reward worker restarted.
