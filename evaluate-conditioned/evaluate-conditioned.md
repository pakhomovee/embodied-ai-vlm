# Evaluating conditioned agents

Interactive player for registered Craftax agents. The v7 agent uses the latest saved checkpoint from job 1996996, round 260; training was still running when it was copied.

From the repository root:

```bash
uv sync --project evaluate-conditioned --frozen
uv run --project evaluate-conditioned --frozen python evaluate-conditioned/player.py
```

Open http://127.0.0.1:8769. The frozen PPO-RNN teacher checkpoint must also be present at `craftax-ReMDM-planner/checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M`.

To add an agent, create a module in `evaluate-conditioned/agents/` exposing `POLICY`, `CHECKPOINTS` (paths within this folder), and `VERSION`, then register it and select it in `evaluate-conditioned/player.py`. The policy must implement the interface used by `ppo-rnn-goal-shared/player.py`.

## Paired rollout comparison

The neutral teacher and v7 conditioned policy ran on the same 256 seeds, with a 1,000-step cap. V7 receives subgoals from CrafterDojo's `StagedKnowledgeGraphPlanner` with diamond as the target; a small adapter maps its mine, place, and craft steps to v7 goals and replans after 60 steps without success. This uses the upstream planner without its Steve-1 controller or optional survival manager. After the plan finishes, the policy uses neutral actions.

The table shows the percentage of games with each Craftax achievement. Mean step is the first achievement among successful games; — means none. Episode length includes capped games. The snapshot uses the round-260 v7 checkpoint, not the final trained policy.

| Agent | Mean episode length | Terminated before cap |
| --- | ---: | ---: |
| Neutral | 348.7 | 98.0% |
| Planner + v7 | 327.8 | 99.2% |

### How games ended

Finding diamond does not end the episode. Games continue until death or the 1,000-step benchmark cap. Causes are based on replaying the terminal transition with the same random key. Mob damage includes zombies and arrows; depleted necessities means health reached zero from missing food, drink, or energy. If multiple lethal effects occur in one transition, the first lethal effect in the game update is counted.

| End cause | Neutral games | Planner + v7 games |
| --- | ---: | ---: |
| Lava | 62.5% | 69.1% |
| Mob damage | 15.2% | 10.2% |
| Depleted necessities | 20.3% | 19.9% |
| 1,000-step cap | 2.0% | 0.8% |

### Achievements

| Achievement | Neutral games | Neutral mean step | Planner + v7 games | Planner + v7 mean step |
| --- | ---: | ---: | ---: | ---: |
| collect wood | 100.0% | 12.5 | 100.0% | 12.8 |
| place table | 100.0% | 25.3 | 100.0% | 25.1 |
| eat cow | 99.2% | 77.4 | 100.0% | 68.8 |
| collect sapling | 100.0% | 10.7 | 100.0% | 10.5 |
| collect drink | 98.4% | 86.4 | 98.8% | 84.6 |
| make wood pickaxe | 100.0% | 26.4 | 100.0% | 26.1 |
| make wood sword | 100.0% | 31.7 | 99.2% | 30.5 |
| place plant | 100.0% | 11.7 | 99.6% | 11.4 |
| defeat zombie | 100.0% | 104.2 | 100.0% | 106.7 |
| collect stone | 100.0% | 36.7 | 100.0% | 37.4 |
| place stone | 100.0% | 37.7 | 100.0% | 38.4 |
| eat plant | 2.0% | 691.8 | 0.0% | — |
| defeat skeleton | 92.2% | 126.6 | 95.7% | 128.5 |
| make stone pickaxe | 98.8% | 79.5 | 100.0% | 72.7 |
| make stone sword | 99.6% | 69.2 | 99.6% | 63.0 |
| wake up | 80.5% | 80.0 | 30.5% | 281.2 |
| place furnace | 100.0% | 40.4 | 100.0% | 41.5 |
| collect coal | 99.6% | 82.4 | 99.6% | 78.7 |
| collect iron | 97.3% | 116.6 | 98.8% | 114.5 |
| collect diamond | 18.8% | 233.1 | 24.6% | 206.6 |
| make iron pickaxe | 89.5% | 205.9 | 97.3% | 150.7 |
| make iron sword | 96.9% | 146.0 | 82.0% | 174.7 |

Raw per-episode data and settings are in [comparison.json](results/comparison.json). Rerun from the repository root:

```bash
uv run --project evaluate-conditioned --frozen python evaluate-conditioned/evaluate.py
```
