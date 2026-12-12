# Goal-conditioned PPO-RNN for Craftax-Classic

A small goal-embedding MLP adds residual action logits to the frozen pretrained PPO-RNN. Pass a goal from `GOAL_IDS` or leave the goal at `neutral` (0) to use the original PPO-RNN policy. The GRU carry and critic stay goal-independent, so goals can change between steps.

```sh
uv sync
uv run python train.py
```

Edit `Config` in `train.py`. The default uses [rollout-dataset](../rollout-dataset) records when present and generates branches in memory otherwise. Set `source="live"` to collect fresh base episodes each round. Saved replay needs `records.jsonl`, `states.npz`, and `stats.json` from the same run and the PPO-RNN checkpoint that created it. The default checkpoint is the sibling planner's Craftax-Classic 1B-step expert.

Training imitates each branch's actions and contrasts sibling goals at their first differing action after a shared observation and action prefix. Evaluation pairs the conditioned and neutral policies on held-out states with identical random keys and counts trials where the requested goal is the first detected event.

`artifacts/adapter.msgpack` is loaded with `GoalPolicy.load_adapter(path)`. Build the policy with the PPO-RNN expert and the environment's action count. Call `policy.act(params, obs, done, hidden, key, goal=GOAL_IDS["collect_wood"])` with batched observations and flags, and carry the returned hidden state forward. `artifacts/metrics.json` records the checkpoint and results.

**Local smoke run** on the saved dataset held out one base episode. The conditioned policy completed 8/12 trials within 30 steps and neutral completed 7/12.
