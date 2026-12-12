# Goal-conditioned PPO-RNN for Craftax-Classic

A small goal-embedding MLP adds residual action logits to the frozen pretrained PPO-RNN. Pass a goal from `GOAL_IDS` or leave the goal at `neutral` (0) to use the original PPO-RNN policy. The GRU carry and critic stay goal-independent, so goals can change between steps.

```sh
(cd ppo-rnn-goal && uv sync)
(cd ppo-rnn-goal && uv run python train.py)
```

Run the interactive policy viewer from the repository root:

```sh
(cd ppo-rnn-goal && uv run python viewer.py)
```

Open [http://127.0.0.1:8766](http://127.0.0.1:8766). Select a task to condition the policy, or choose **Neutral** to use the pretrained PPO-RNN freely. **Run freely** continuously samples actions; **Step** advances once. The viewer loads `hpc-artifacts/adapter.msgpack` from HPC run 1989141. Start a new episode to change the random seed.

Edit `Config` in `train.py`. The default uses [rollout-dataset](../rollout-dataset) records when present and generates branches in memory otherwise. Set `source="live"` to collect fresh base episodes each round. Saved replay needs `records.jsonl`, `states.npz`, and `stats.json` from the same run and the PPO-RNN checkpoint that created it. The default checkpoint is the sibling planner's Craftax-Classic 1B-step expert.

Training imitates each branch's actions and contrasts sibling goals at their first differing action after a shared observation and action prefix. Evaluation pairs the conditioned and neutral policies on held-out states with identical random keys and counts trials where the requested goal is the first detected event.

`artifacts/adapter.msgpack` is loaded with `GoalPolicy.load_adapter(path)`. Build the policy with the PPO-RNN expert and the environment's action count. Call `policy.act(params, obs, done, hidden, key, goal=GOAL_IDS["collect_wood"])` with batched observations and flags, and carry the returned hidden state forward. `artifacts/metrics.json` records the checkpoint and results.

**Local smoke run** on the saved dataset held out one base episode. The conditioned policy completed 8/12 trials within 30 steps and neutral completed 7/12.

## HPC benchmark

Run 1989141 trained for 6,300 updates over 21 live-data rounds on an A100 GPU (27 minutes 32 seconds). On 25 matched trials from two held-out episodes, with a 30-step limit, the final policy completed 12/25 goals (48%), versus 8/25 (32%) for neutral PPO-RNN. The best evaluated checkpoints completed 15/25 (60%). The checkpoints used the same small held-out set, so the results are preliminary.

![Training losses and held-out goal completion](hpc-learning-curve.png)

Losses show every update and a 100-update moving average. Success was measured at the seven marked checkpoints on the same 25 held-out trials; lines between them are interpolated. Regenerate the figure from the copied HPC metrics with `(cd ppo-rnn-goal && uv run python plot_hpc_curve.py)`.
