# Short-block actor–critic alternative

See [the team handoff guide](HANDOFF_START_HERE.md) for complete startup commands and option scopes.

`craftax_rl.block_train` implements synchronous A2C with a learned image-value critic and generalized advantage estimation (GAE). Unlike the episode-GRPO loop, it collects only **16 turns per game** by default, computes a value bootstrap for unfinished games, updates the actor and critic, publishes the new actor weights, and continues the same games. A block ending is not treated as death or a reset.

This is an alternative policy and training setup, not a drop-in continuation of an existing GRPO checkpoint. It is **A2C, not PPO**: one policy-gradient update per freshly collected block, without repeated optimization epochs or PPO clipping. The actor retains the repository's Score Centering loss and model implementation.

## Explicit design choices

- Eight persistent games × 16 turns = 128 transitions per update by default. Each turn may still generate up to 1,024 thinking tokens, so wall-clock speedup requires measurement.
- Every action starts a fresh engine session with rules, the current image and bounded text history of recent reasoning, replies, actions and observed outcomes. Default: 8 turns, at most 16,000 serialized characters. Older images are not retained. That makes each block truly use the newly published policy, without hidden states or KV caches computed with old weights.
- A small CNN critic sees only resized rendered observations (84×84 RGB); no privileged environment state, future observations or achievement labels are critic inputs.
- GAE uses `delta[t] = reward[t] + gamma * continuation[t] * V(next) - V(current)`, then `A[t] = delta[t] + gamma * lambda * continuation[t] * A[t+1]`. The final nonterminal step bootstraps from the block-end observation. A true environment `done` masks both bootstrap and GAE recursion, including when the next state is a reset from another episode. The environment's finite-horizon time limit is treated as terminal, matching its `done` contract; there is no extra artificial episode time limit in this collector.
- The policy loss sums sampled-token log probabilities and averages transitions; injected/prompt tokens remain excluded by the existing trainer. The critic minimizes half squared error to detached `A + V` targets.
- Collector and trainer alternate at a barrier. The collector waits until the complete weight publication succeeds before stepping further. All token versions in every record must match the current actor; malformed, empty and stale records abort the block before gradients are accumulated.
- Checkpoints contain actor master weights/optimizer, critic weights/optimizer, configuration and block number. Automatic resume of live environment state is deliberately not implemented: use a fresh run directory. The checkpoint is useful for evaluation and future explicit restart support.

## Isolated launch

Use two **available, dedicated** GPUs and a free engine port. Do not run these commands on GPUs already occupied by the baseline. The example assumes engine GPU 0 and trainer GPU 1; change them for your allocation.

Engine terminal, from the repository:

```sh
CUDA_VISIBLE_DEVICES=0 TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.engine_server --port 8102 --max-games 8
```

Trainer terminal, from the same checkout:

```sh
TRITON_DEFAULT_FP_FUSION=1 /data/envs/rl/bin/python -m craftax_rl.block_train \
  --directory runs/block-a2c-smoke \
  --endpoint http://127.0.0.1:8102/v1 \
  --device cuda:1 --envs 2 --horizon 2 --updates 2 --keep-records
```

The trainer starts the persistent collector using `/data/envs/harness/bin/python`; override `--harness-python` if needed. Both processes and the engine must share the same filesystem. The engine must initially report version 0, no sessions and no queued requests; the trainer publishes its own initial actor weights before collection. No existing services are stopped or overwritten.

After the two-block GPU smoke test succeeds, a new run can use `--envs 8 --horizon 16 --updates 100` on a freshly started private engine. Run directories must be new. Monitor `metrics.jsonl`: collection/update time, invalid actions, completed episodes, environmental rewards, value loss and gradient norm. `--keep-records` retains block images and token records for auditing; otherwise large block records are removed after the checkpoint and successful weight publication.

## Verification and limits

`tests/test_block_rl.py` tests numerical GAE cases, terminal masking across resets, and the production collector's actual pause/resume control flow with deterministic fake environment/model dependencies. That test verifies the first block is ready while its game is still alive, no extra game steps occur while waiting for the trainer, and the second block resumes at the next step of the same game. A PyTorch CPU test checks that the production CNN critic takes finite gradients and reduces error on detached value targets.

These checks do not establish CUDA kernel compatibility, end-to-end server throughput or improved gameplay. The full VLM two-block GPU smoke subsequently passed on the replacement server; see [SERVER_RUN.md](SERVER_RUN.md). Matched held-out evaluation remains required before claiming better gameplay. For a fair learning comparison, match reactive policy context and initial weights; comparing this directly against the long-context GRPO run also changes policy memory.

## Episode replays

The collector also writes `episode-<episode>-lane-<lane>/meta.json`, `steps.jsonl`, and `frames/` in the run directory. These span block boundaries and are never deleted with disposable training blocks. Run the existing viewer with `--runs runs --port 8770` and select the block run; use Play to replay saved actions. The current frame and previous feedback, thoughts, reply, reward and model version are retained. Completed or interrupted collections have a final frame and explicit end reason. Replay data is not a serialized environment checkpoint. Block timing, critic loss and invalid-action metrics are available in Training metrics.

## Reply format and controlled restart

Block collection defaults to `--reply-tokens 96` and asks for one legal action JSON object. Its engine request enables `stop_on_action`, stopping once the model has produced a complete legal action. This is an output stopping rule, not constrained logits or an expert action override. Other profiles keep their existing defaults. Invalid replies remain recorded and may still occur.

For a fresh run using saved learned parameters, supply `--init-checkpoint /absolute/path/checkpoint.pt`; actor, critic and both optimizers are loaded, then published to a fresh private engine. Environment states and old games are not restored. To stop at a checkpoint boundary, create `<directory>/STOP`; the trainer stops after saving and publishing the current update. Replay data stays available.

## Reasoning memory

`--history-turns 8 --history-chars 16000` is the default for the block trainer and collector. Each game's recent reasoning, replies, actions, validity, actual outcomes, rewards and new achievements are included in the next user prompt. This state survives training-block boundaries; only a real episode termination clears it. Current feedback and image are always supplied. `--history-turns 0` disables memory for an ablation.

History is re-tokenized and processed with the current weights on every action, so weight publication never leaves an old-weight KV/recurrent state in use. It is prompt context, not re-sampled output: history tokens receive no policy-gradient loss. The engine record contains the exact conditioning text, and the viewer exposes it in each user message. Oldest history entries are dropped when the character budget is reached; if the latest thought alone is too long, its omission is explicitly marked while preserving the last action/outcome.

This restores bounded continuity, not unlimited episodic memory or a guarantee that past reasoning is correct. Prompt text tells the policy to check earlier reasoning against observed outcomes. Longer input can increase update time.
