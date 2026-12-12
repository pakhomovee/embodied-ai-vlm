# Large hybrid distillation: summary

This document summarizes the last distillation run in this folder. The full run description is in [README.md](./README.md). The student is trained to imitate CrafterVPT-tiny, which sees pixels, from a symbolic observation.

## Architecture

### Teacher: CrafterVPT-tiny (image Tiny)

Source: [info/MODELS.md](../info/MODELS.md).

- **Input:** RGB frames, 144 × 144 × 3, scaled to [0, 1].
- **Front end:** IMPALA CNN with 15 conv layers (16 / 32 / 32 channels per stack), then Dense 10,368 → 256 and Linear 256 → 128.
- **Recurrent core:** Transformer-XL with 2 blocks, hidden size 128, 4 heads, attention memory 128.
- **Output:** policy head over 17 actions, plus a value head.
- **Parameters:** 3,232,165.

### Student: large hybrid

Source: [model.py](./model.py).

- **Input:** symbolic observation of 1,357 features. This is a 7 × 9 × 21 map (1,323 features) plus 34 scalar features.
- **Spatial branch:** three 3 × 3 convs (21 → 64 → 64 → 64, ReLU), flatten to 4,032, then Linear → 256 with ReLU. This branch has about 1.12M parameters, mostly in the 4,032 → 256 projection.
- **Scalar branch:** Linear 34 → 128, ReLU, Linear 128 → 128, ReLU.
- **Output head:** concatenate to 384, Linear → 256, ReLU, Linear → 128, ReLU. This head has about 131K parameters.
- **Tiny's core:** the student's 128-dim output replaces Tiny's pixel front end. It feeds Tiny's Transformer-XL (2 blocks, hidden size 128) and Tiny's policy head, which are copied from the teacher and trained at a lower learning rate.
- **Parameters:** 1,696,741 for the whole policy.

## Training

Source: [train.py](./train.py).

- **Loss:** only action-distribution KL, `KL(teacher ‖ student)` per frame over the 17 actions, averaged over frames. There is no embedding MSE. The teacher's distributions come from Tiny on the same states.
- **Optimizer:** AdamW with weight decay 1e-4 and gradient-norm clipping at 1.0.
  - Adapter encoder: learning rate 1e-4.
  - Tiny's Transformer-XL and policy head: learning rate 1e-5.
- **Sequences:** chunks of 64 frames, with the recurrent memory carried across chunks and detached between them.
- **Data collection, per round:** 2 teacher-controlled and 6 student-controlled episodes, each up to 2,048 steps. Tiny labels every visited state.
- **Replay, per round:** one training pass over 12 sampled teacher episodes and 12 sampled student episodes. Replay also includes cached seed datasets from the state-adapter experiment.
- **Validation, every 300 s:** teacher-forced KL on 4 held-out teacher seeds, and gameplay reward on 6 held-out seeds.
- **Checkpoint selection:** `best.pt` is the checkpoint with the highest mean gameplay reward. Ties go to the lower held-out KL.
- **Stopping:** 150-minute training-time limit. The run finished 153 rounds in 8,950 s.
- **Final replay size:** 318 teacher episodes and 978 student episodes.

## Loss plot

![Action KL and held-out gameplay reward by round](./artifacts/training-curve.png)

- **Training KL** is measured during the replay passes. It falls from 1.58 at round 1 to about 0.31–0.33 by round 151.
- **Held-out teacher-forced KL** falls from 1.53 at round 1 to 0.44 at round 139, the best checkpoint. It then plateaus at about 0.44–0.49 after round 105.
- **Held-out gameplay reward** is noisy. It climbs to about 11–13 by round 110 and peaks at 13.85 at round 139. The last check, at round 151, scored 11.38.
- **Source data:** [artifacts/history.json](./artifacts/history.json).

## Benchmark

Source: [artifacts/benchmark.json](./artifacts/benchmark.json), produced by [evaluate.py](./evaluate.py). Both policies play the same 12 unseen seeds (10000–10011) with a 2,048-step cap. Each seed runs both policies, interleaved. The machine was macOS arm64 with 2 torch threads.

| Metric | Image Tiny (teacher) | Large hybrid (student) |
| --- | ---: | ---: |
| Input | 144×144×3 RGB | Symbolic, 1,357 features |
| Steps/s | 111.0 | 463.0 |
| Policy time per step | 8.04 ms | 1.37 ms |
| Mean reward | 19.42 | 12.44 |
| Mean achievements | 19.83 | 13.42 |
| Achievement score | 83.41 | 35.69 |
| Mean episode steps | 1,484 | 436 |
| Episodes reaching the 2,048-step cap | 7/12 | 0/12 |
| Episodes with a wood pickaxe | 12/12 | 10/12 |
| Episodes with an iron pickaxe | 10/12 | 0/12 |
| Episodes with an iron sword | 10/12 | 1/12 |
| Episodes with a diamond | 5/12 | 0/12 |
| Episodes that eat a plant | 1/12 | 0/12 |
| Parameters (whole policy) | 3,232,165 | 1,696,741 |

**Note on timings:** the timings above come from `benchmark.json`. The README's comparison table lists different Image Tiny timings (141.8 steps/s, 6.34 ms). Those values do not match this file.

**Takeaways:** the student reaches about two-thirds of the teacher's mean reward with about half the parameters. It runs about 4× the steps per second (1.37 ms versus 8.04 ms per policy step). It never reaches the step cap, and it never collects a diamond or eats a plant.

## Inventory ablation

Source: [ablate_inventory.py](./ablate_inventory.py), output [artifacts/inventory_ablation.json](./artifacts/inventory_ablation.json). The script perturbs only the student's input at every step and does not retrain anything. It uses torch with 2 threads, seed 0, eval mode, and the same memory handling as `train.run_episodes`. Runtime was 96 s.

**Input layout (verified against the live Craftax state over 129 steps).** The brief assumed 34 scalars = 22 + 12 inventory. The 22 renderer scalars include the 12 inventory counts. The other 12 are arrow features that `encode_state` appends: three slots × (offset_y, offset_x, direction_y, direction_x). The layout is: inventory at k 0–11 (absolute 1323–1334), health/food/drink/energy at k 12–15, facing one-hot at k 16–19, light at k 20, sleeping at k 21, and arrows at k 22–33. The map comes first and the scalars follow it.

**Conditions.** `inventory_shuffle` draws inventory vectors from other frames of the eval set for teacher-forced KL, and from a pool of 5,235 baseline gameplay timesteps for gameplay. `control_random_group` is the mean of 3 random groups of 12 non-inventory scalars.

**A and B. Teacher-forced KL on 4 held-out teacher seeds, and gameplay on seeds 10000–10011 (2,048-step cap).** The baseline matches the benchmark row above and `train.run_episodes` (KL 0.4377). Reward and achievements are reported as mean ± SEM. Δ reward is the paired difference from baseline ± 2 SE, over the same 12 seeds.

| Condition | KL | Δ KL | Reward | Δ reward (±2 SE) | Achievements | Episode steps | Wood pickaxe | Stone pickaxe | Iron pickaxe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.438 | — | 12.44 ± 1.02 | — | 13.42 | 436 | 10/12 | 7/12 | 0/12 |
| inventory_zero | 0.849 | +93.9% | 4.30 ± 0.32 | −8.14 ± 2.02 | 5.17 | 248 | 0/12 | 0/12 | 0/12 |
| inventory_shuffle | 0.782 | +78.7% | 8.32 ± 1.11 | −4.13 ± 2.78 | 9.25 | 338 | 10/12 | 4/12 | 0/12 |
| control_intrinsics_shuffle | 0.536 | +22.3% | 10.82 ± 0.68 | −1.63 ± 2.25 | 11.75 | 289 | 11/12 | 7/12 | 1/12 |
| control_random_group (mean of 3 draws) | 1.228 | +180.4% | 6.85 ± 0.42 | −5.59 ± 1.86 | 7.78 | 203 | 11.7/12 | 1/12 | 0/12 |

Per-action teacher-forced KL, top 5 actions by the `inventory_shuffle` increase. Frame counts are small (5–21 frames per action), so these values are noisy.

| Action | Frames | baseline | inventory_zero | inventory_shuffle | intrinsics_shuffle | random_group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAKE_WOOD_PICKAXE | 21 | 0.804 | 4.794 | 5.055 | 0.911 | 1.181 |
| PLACE_TABLE | 18 | 0.906 | 5.455 | 4.904 | 1.042 | 1.604 |
| MAKE_STONE_PICKAXE | 20 | 1.234 | 7.564 | 4.953 | 1.194 | 1.587 |
| MAKE_IRON_SWORD | 7 | 0.608 | 7.915 | 4.079 | 0.637 | 0.820 |
| PLACE_PLANT | 5 | 0.720 | 3.161 | 3.931 | 2.663 | 2.609 |

**C. First scalar Linear (34 → 128), `policy.net.img_process.scalar[0]`.** The L2 norm is taken over each input's weight column. Sensitivity is the mean absolute change in the student's action log-probabilities when that single input is raised by +0.1, over the validation frames. The student outputs log-softmax, so the sensitivity is in log-probability units, not raw logits.

| Rank | Feature | Index | L2 norm of weight column | Mean abs Δ log-prob (+0.1) |
| ---: | --- | ---: | ---: | ---: |
| 1 | inventory_wood | 1323 | 1.7676 | 0.29275 |
| 2 | is_sleeping | 1344 | 1.4371 | 0.14308 |
| 3 | inventory_sapling | 1328 | 1.4111 | 0.11611 |
| 4 | inventory_wood_pickaxe | 1329 | 1.3422 | 0.08113 |
| 5 | inventory_iron_pickaxe | 1331 | 1.3333 | 0.12705 |
| 6 | inventory_iron_sword | 1334 | 1.3244 | 0.14127 |
| 7 | inventory_stone_sword | 1333 | 1.3199 | 0.18814 |
| 8 | inventory_stone | 1324 | 1.2695 | 0.11711 |
| 9 | inventory_stone_pickaxe | 1330 | 1.2575 | 0.10735 |
| 10 | health | 1335 | 1.2336 | 0.10288 |
| 11 | light_level | 1343 | 1.2293 | 0.08426 |
| 12 | energy | 1338 | 1.2231 | 0.07580 |
| 13 | drink | 1337 | 1.2170 | 0.09225 |
| 14 | inventory_diamond | 1327 | 1.2107 | 0.13132 |
| 15 | facing_1 | 1340 | 1.2059 | 0.08277 |
| 16 | inventory_iron | 1326 | 1.1694 | 0.12181 |
| 17 | inventory_wood_sword | 1332 | 1.1594 | 0.05694 |
| 18 | facing_3 | 1342 | 1.1387 | 0.08177 |
| 19 | food | 1336 | 1.1160 | 0.05024 |
| 20 | inventory_coal | 1325 | 1.1144 | 0.07376 |
| 21 | facing_0 | 1339 | 1.0998 | 0.07357 |
| 22 | facing_2 | 1341 | 1.0790 | 0.07216 |
| 23 | arrow2_direction_y | 1355 | 1.0509 | 0.03985 |
| 24 | arrow2_offset_x | 1354 | 1.0434 | 0.04219 |
| 25 | arrow1_direction_x | 1352 | 1.0034 | 0.03786 |
| 26 | arrow2_offset_y | 1353 | 0.9934 | 0.03901 |
| 27 | arrow2_direction_x | 1356 | 0.9688 | 0.03424 |
| 28 | arrow0_direction_x | 1348 | 0.9436 | 0.02798 |
| 29 | arrow1_offset_y | 1349 | 0.9332 | 0.03103 |
| 30 | arrow0_offset_y | 1345 | 0.9163 | 0.03412 |
| 31 | arrow1_offset_x | 1350 | 0.9071 | 0.03785 |
| 32 | arrow1_direction_y | 1351 | 0.8908 | 0.03056 |
| 33 | arrow0_direction_y | 1347 | 0.8696 | 0.02774 |
| 34 | arrow0_offset_x | 1346 | 0.8352 | 0.02776 |

Column norms and sensitivity agree on the top input (inventory_wood). Inventory inputs have the largest mean sensitivity (about 0.13 on average, versus about 0.03 for arrows). `is_sleeping` is a binary input that is rarely active, so its high norm and sensitivity should be read with care.

**Verdict (user rule: inventory_shuffle KL increase < 10% and no reward or achievement change beyond seed noise means the student ignores the inventory):**

- Teacher-forced KL rises 78.7% under inventory_shuffle, against 22.3% under the intrinsics control. Inventory_zero raises it 93.9%. The student depends on the inventory input.
- Gameplay degrades under inventory_shuffle (reward −4.13 ± 2.78, achievements −4.17 ± 2.83, both beyond 2 SE), and inventory_zero is the strongest effect (reward 4.30). The random-group control drops reward by −5.59 ± 1.86, so the gameplay drop is not specific to the inventory.
- Result by the rule: the student uses its inventory, so the input fix is lower priority. The KL evidence is clear. The gameplay evidence is moderate, because 12 seeds and the random-group control leave the inventory effect within control variability.
