# Crafting tasks and observations

Native success reads Craftax Classic 1.7.0 achievement flags after the step. The stage columns in the report count COLLECT_WOOD, PLACE_TABLE, MAKE_WOOD_PICKAXE, COLLECT_STONE, MAKE_STONE_PICKAXE. Place a table on the cell in front for two wood. Either pickaxe craft requires a table in the eight neighboring cells. The wooden recipe consumes one wood. Mining stone requires a wooden pickaxe and DO facing stone. The stone recipe consumes one wood and one stone. The craft operation itself does not separately test possession of the wooden tool. A from-scratch teacher collects three wood on A or four on B. Both tasks use ordinary resets. Classic checks actual inventory and table proximity during each craft.

| ID | Native action | ID | Native action |
|---:|---|---:|---|
| 0 | NOOP | 9 | PLACE_FURNACE |
| 1 | LEFT | 10 | PLACE_PLANT |
| 2 | RIGHT | 11 | MAKE_WOOD_PICKAXE |
| 3 | UP | 12 | MAKE_STONE_PICKAXE |
| 4 | DOWN | 13 | MAKE_IRON_PICKAXE |
| 5 | DO | 14 | MAKE_WOOD_SWORD |
| 6 | SLEEP | 15 | MAKE_STONE_SWORD |
| 7 | PLACE_STONE | 16 | MAKE_IRON_SWORD |
| 8 | PLACE_TABLE | | |

The training maps are seeds 2000–2199, development 3000–3019, and final 4000–4039 inclusive. Both tasks and both versions of any paired map always share a split. The final seeds are reserved. The Craftax environment uses the pilot's split reset key and one split step key per executed action. RGB data are native 63×63×3 uint8. Episode identity is (split, seed, task, paired). Tick starts at zero. End marks termination or truncation. Previous action is initially NOOP. Teacher stage labels have their own field. The ordinary network receives RGB, goal and previous action. Only the diagnostic teacher and scorer inspect simulator state. PPO observes RGB alone with Task A fixed. Metrics and flags never enter its actor. The dev set is reused for diagnosis and selection, so scores are descriptive.

Task C uses the same A seed and goal with inventory wood set to three, then renders the complete reset observation again. The HUD now visibly shows wood. On every development pair the teacher switches its initial stage from gather to place. Receiving wood alone does not earn the native collection achievement. C has its own denominator and never enters native scores or training. See [paired screens](metrics/paired-reset.png).

The cloning CNN has three 3×3 strided convolutions (32, 64, 64), ReLU and a dense 128-unit visual embedding. A native action head receives the embedding, task and previous executed action. The expert adds a six-way subgoal. B2 adds a 128-unit GRU. All train in FP32, Adam 0.001, one process, zero loader workers. The recurrent loader carries unfinished episodes across shard boundaries, pads groups of 16 episodes, unrolls 16 ticks per update, masks padding, and recomputes prior hidden state from the episode start under the current weights. The two cloning policies receive identical demonstration transitions. A recurrent minibatch can contain padded steps, so optimizer step count differs. Evaluation uses greedy actions and resets memory each episode. Every action is dispatched through env.step and the next decision receives its rendered observation. Expert subgoals update every four actions across oracle, recipe and completed planner modes. Teacher labels used in original expert training are aligned at individual decisions.

Paper sections 3.3–4.1 and appendix D.4 distinguish native pixel observations from the flattened symbolic inputs used for the headline benchmarks. The authors' width-512 four-layer MLP and massive accelerator batches are different from this hardware and task. The baseline code contains a separate pixel CNN branch. A throughput figure for symbolic observations cannot be extrapolated to our pixel learner. [Paper](https://proceedings.mlr.press/v235/matthews24a.html) · [Upstream source](https://github.com/MichaelTMatthews/Craftax_Baselines/blob/7ce36fa05b84a2c9e758012f1e6da402e1e3a891/ppo.py)
