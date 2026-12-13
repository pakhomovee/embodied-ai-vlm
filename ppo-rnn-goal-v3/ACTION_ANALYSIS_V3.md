# PPO-RNN V3 action analysis

Job `1993546` round-21 checkpoint, replayed locally on 200 matched held-out trials per policy.
Each trial runs for up to 30 steps and succeeds when its requested goal is the first unambiguous outcome.

![Action counts and trial success rates by policy](results/action_usage_1993546.png)

Execution counts include every occurrence before the trial stops. Each success-rate denominator counts trials that used the action at least once, including failures, timeouts, and ambiguous endings. A trial can contribute to multiple action rows. These rates describe association with trial success.

| Action | Conditioned executions | Conditioned successful trials | Neutral executions | Neutral successful trials |
|---|---:|---:|---:|---:|
| Do | 409 | 34/125 (27.2%) | 217 | 12/151 (7.9%) |
| Down | 101 | 16/44 (36.4%) | 176 | 6/61 (9.8%) |
| Left | 88 | 9/42 (21.4%) | 170 | 5/64 (7.8%) |
| Right | 101 | 17/44 (38.6%) | 132 | 3/53 (5.7%) |
| Up | 61 | 10/39 (25.6%) | 171 | 4/68 (5.9%) |
| Place Stone | 46 | 14/16 (87.5%) | 6 | 0/6 (0.0%) |
| Place Furnace | 41 | 26/28 (92.9%) | 10 | 4/10 (40.0%) |
| Place Table | 8 | 7/8 (87.5%) | 14 | 1/13 (7.7%) |
| Make Iron Sword | 6 | 1/5 (20.0%) | 15 | 1/12 (8.3%) |
| Make Stone Sword | 7 | 5/7 (71.4%) | 10 | 0/10 (0.0%) |
| Make Stone Pickaxe | 8 | 4/8 (50.0%) | 8 | 1/8 (12.5%) |
| Make Wood Pickaxe | 2 | 2/2 (100.0%) | 11 | 1/11 (9.1%) |
| Make Iron Pickaxe | 1 | 1/1 (100.0%) | 12 | 2/10 (20.0%) |
| Make Wood Sword | 2 | 2/2 (100.0%) | 8 | 1/6 (16.7%) |
| Noop | 0 | — | 8 | 0/5 (0.0%) |
| Place Plant | 2 | 0/2 (0.0%) | 6 | 1/6 (16.7%) |
| Sleep | 2 | 0/2 (0.0%) | 3 | 0/2 (0.0%) |

Overall replay success was 93/200 for conditioned and 20/200 for neutral.
