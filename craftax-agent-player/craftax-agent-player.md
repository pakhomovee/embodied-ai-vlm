# Craftax agent player

Interactive player for registered Craftax agents. The v7 agent uses the latest saved checkpoint from job 1996996, round 260; training was still running when it was copied.

From the repository root:

```bash
uv sync --project craftax-agent-player --frozen
uv run --project craftax-agent-player --frozen python craftax-agent-player/player.py
```

Open http://127.0.0.1:8769. The frozen PPO-RNN teacher checkpoint must also be present at `craftax-ReMDM-planner/checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M`.

To add an agent, create a module in `craftax-agent-player/agents/` exposing `POLICY`, `CHECKPOINTS` (paths within this folder), and `VERSION`, then register it and select it in `craftax-agent-player/player.py`. The policy must implement the interface used by `ppo-rnn-goal-shared/player.py`.
