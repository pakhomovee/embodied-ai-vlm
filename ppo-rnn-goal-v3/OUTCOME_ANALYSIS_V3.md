# PPO-RNN V3 outcome analysis

Job `1993546` evaluated both policies on the same 200 held-out trials at round 21. A trial succeeds when its requested outcome occurs first without a simultaneous event. All attempts count in the denominator. A dash indicates zero attempts.

![Matched held-out attempt counts and success rates by requested outcome](results/outcome_success_1993546.png)

Training counts cover all 21 rounds. The collection policy and the mix of eligible outcomes changed during training.

| Requested outcome | Training successes / attempts | Held-out conditioned | Held-out neutral |
|---|---:|---:|---:|
| Place furnace | 19,638/83,836 (23.4%) | 26/32 (81.2%) | 4/32 (12.5%) |
| Collect sapling | 7,412/106,796 (6.9%) | 7/28 (25.0%) | 0/28 (0.0%) |
| Place stone | 14,256/56,172 (25.4%) | 14/27 (51.9%) | 0/27 (0.0%) |
| Collect stone | 19,947/56,060 (35.6%) | 11/21 (52.4%) | 5/21 (23.8%) |
| Collect wood | 14,784/42,796 (34.5%) | 10/18 (55.6%) | 4/18 (22.2%) |
| Collect drink | 4,351/32,196 (13.5%) | 0/12 (0.0%) | 1/12 (8.3%) |
| Place table | 9,434/24,496 (38.5%) | 7/12 (58.3%) | 1/12 (8.3%) |
| Eat cow | 3,798/30,696 (12.4%) | 1/9 (11.1%) | 0/9 (0.0%) |
| Collect coal | 5,676/32,120 (17.7%) | 1/6 (16.7%) | 1/6 (16.7%) |
| Make wood pickaxe | 1,527/13,132 (11.6%) | 1/6 (16.7%) | 1/6 (16.7%) |
| Collect iron | 4,607/19,132 (24.1%) | 2/5 (40.0%) | 0/5 (0.0%) |
| Make stone pickaxe | 2,028/8,188 (24.8%) | 4/5 (80.0%) | 0/5 (0.0%) |
| Make stone sword | 2,618/9,356 (28.0%) | 5/5 (100.0%) | 0/5 (0.0%) |
| Defeat skeleton | 2,708/10,256 (26.4%) | 1/4 (25.0%) | 1/4 (25.0%) |
| Defeat zombie | 4,172/17,960 (23.2%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Make wood sword | 3,779/11,792 (32.0%) | 2/3 (66.7%) | 1/3 (33.3%) |
| Place plant | 915/3,984 (23.0%) | 0/2 (0.0%) | 0/2 (0.0%) |
| Collect diamond | 241/684 (35.2%) | 0/1 (0.0%) | 0/1 (0.0%) |
| Make iron pickaxe | 711/1,004 (70.8%) | 1/1 (100.0%) | 1/1 (100.0%) |
| Eat plant | — | — | — |
| Make iron sword | 752/1,048 (71.8%) | — | — |
| Wake up | 369/436 (84.6%) | — | — |
