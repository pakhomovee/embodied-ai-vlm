# DeepSeek Craftax benchmark

30 first-life games, seeds 10000–10029, with DeepSeek Flash and the same prompts as llm-play; limit 2048 steps. PPO-RNN uses its existing 32-environment first-life baseline (seed 0, 1024 environment steps, temperature 1). Different seeds and observation representations mean this is not a paired comparison.

Completed: 25/30. Stopped: 5. In progress: 0.

| Metric | DeepSeek | PPO-RNN |
| --- | ---: | ---: |
| Mean first-life return | 11.248 | 18.350 |
| Mean episode length | 218.8 | 292.6 |

For the 16 completed games that ran without interruption, mean wall-clock time was **602 seconds (10.0 minutes)** per game. Other games were resumed, so their summary times omit earlier segments. Multiple games ran concurrently, and timing includes API latency and local computation.

Estimated API cost so far: **$6.243699 USD** across 7747 reported requests, including stopped episodes. The estimate uses peak token prices, so actual off-peak charges may be lower. Calls without usage cannot be counted. A separate connectivity check cost an estimated $0.000003.

## Achievement rates

| Achievement | DeepSeek | PPO-RNN |
| --- | ---: | ---: |
| collect_wood | 100.0% | 100.0% |
| place_table | 100.0% | 100.0% |
| eat_cow | 72.0% | 93.8% |
| collect_sapling | 16.0% | 100.0% |
| collect_drink | 72.0% | 96.9% |
| make_wood_pickaxe | 100.0% | 100.0% |
| make_wood_sword | 96.0% | 96.9% |
| place_plant | 4.0% | 100.0% |
| defeat_zombie | 76.0% | 100.0% |
| collect_stone | 100.0% | 100.0% |
| place_stone | 12.0% | 100.0% |
| eat_plant | 0.0% | 0.0% |
| defeat_skeleton | 4.0% | 87.5% |
| make_stone_pickaxe | 88.0% | 90.6% |
| make_stone_sword | 80.0% | 93.8% |
| wake_up | 12.0% | 84.4% |
| place_furnace | 88.0% | 100.0% |
| collect_coal | 80.0% | 93.8% |
| collect_iron | 56.0% | 90.6% |
| collect_diamond | 0.0% | 18.8% |
| make_iron_pickaxe | 48.0% | 87.5% |
| make_iron_sword | 12.0% | 90.6% |


DeepSeek JSONL logs and per-seed output are in `runs/benchmark-30/`. PPO-RNN results: [expert_local.json](../craftax-ReMDM-planner/results/inference/expert_local.json). From the repository root, run `cd deepseek-play && uv run report_benchmark.py` to refresh this report.
