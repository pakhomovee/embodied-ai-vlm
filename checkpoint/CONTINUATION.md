# Crafting checkpoint · continued experiments

## Closed-loop behavior

All comparisons use development seeds 3000–3019. Each column counts maps out of 20. Craft-ready means the teacher would issue MAKE_STONE_PICKAXE in a pre-action state visited by the learner. The supplied-wood column is Task C, scored separately from native starts.

| Policy | A wood tool | B wood tool | B mined stone | B craft-ready | B stone tool | C supplied wood |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 15 | 14 | 5 | 1 | 0 | 19 |
| Stage-balanced CNN | 13 | 14 | 9 | 0 | 0 | 20 |
| GRU · 6 epochs | 4 | 5 | 1 | 0 | 0 | 18 |
| Same GRU · 10 epochs | 11 | 11 | 5 | 3 | 3 | 19 |
| Original expert + oracle | 14 | 12 | 7 | 1 | 1 | 20 |
| Cadence-matched expert + oracle | 17 | 15 | 8 | 3 | 2 | 19 |
| Same expert + recipe | 16 | 13 | 6 | 2 | 2 | 19 |
| Late B demonstrations · reserve wood | 15 | 11 | 7 | 3 | 2 | 18 |
| Late B demonstrations · defer last wood | 16 | 15 | 12 | 7 | 6 | 18 |

**Rare actions.** At the same 714 updates and 7,603 available demonstrated moves, equalizing stage frequency raised teacher-state stone-craft accuracy from 11/20 to 18/20. It produced zero stone tools on rollout. Eight of the nine stone-mining episodes subsequently needed another wood, and the ninth needed to return to the table. The policy never reached a craft-ready state. [Per-turn labels](metrics/cnn-balanced-ordinary.json)

**Correct subgoals.** Matching the four-action instruction cadence during training raised the oracle expert from 14 to 17 wooden tools and from one to two stone tools. Only seed 3017 changed wooden completion between the cadence-matched oracle and recipe. The two modes succeeded on identical stone maps and identical supplied-wood maps. All four expert comparisons used six epochs, Adam 0.001 and the same teacher examples. [Oracle](metrics/expert-period4-oracle.json) · [Fixed recipe](metrics/expert-period4-recipe.json)

**Recovering after mining.** We changed the order of a competent teacher’s ordinary-start demonstration. The control reserved the final wood before mining (128/128 training successes). The alternative mined first and then gathered the missing wood (127/128). Of 1,024 sampled late decisions, 345 in the alternative required gathering, compared with zero in the control. Both CNNs also saw the same 1,024 replay examples and took 128 additional updates. The alternative earned the native stone achievement on six maps, the control on two. They shared one successful map. [Per-seed measurements and training budgets](metrics/continuation-training.json)

The GRU continuation reuses the six-epoch checkpoint and receives four further passes over the same examples. Its ten-epoch result has a larger imitation budget. The original six-epoch comparison remains in the table.

[Original checkpoint](REPORT.md) · [Task and observation definitions](PROTOCOL.md)


## Frozen planner versus correct instructions

The same frozen action expert received a completed instruction every four actions. Across ordinary wooden maps it succeeded on 16/20 with SmolVLM, 14/20 with the oracle, and 14/20 with the fixed recipe. Across stone maps the counts were 0/20, 1/20, and 0/20. The planner-driven expert mined stone on 8/20 maps. Correcting the subgoal by itself produced little improvement for this checkpoint.

The frozen planner often supplied an inappropriate instruction. It matched the teacher on 10/475 update decisions. At reset it selected one of the two tool-crafting instructions on every map. On all 20 scene pairs it gave the same first instruction before and after the three wood appeared. The expert nevertheless completed 20/20 supplied-wood episodes. Paired completion alone would have credited the planner for scene sensitivity it did not exhibit. We reconstructed all 60 episodes on CPU and verified every action-time RGB hash before assigning teacher labels. [Completed instructions](metrics/partial-plan/completed.json) · [Frame and subgoal audit](metrics/partial-plan/completed-audit.json)

On the 1,844 frames actually visited by this planner, we reproduced all 1,844 executed actions with the saved expert. Holding frame, goal and previous action fixed, all six possible instructions produced the same action on 1,352 frames (73.3%). Substituting the periodic oracle instruction changed 383 actions and raised agreement with the teacher’s immediate action from 453/1,844 to 681/1,844. A live control that repeated the requested tool’s craft instruction throughout scored 15/20 wood, 0/20 stone and 20/20 supplied wood. These measurements explain how a weak stage selector can retain wooden-tool completion. [Same-frame counterfactuals](metrics/partial-plan/sensitivity.json) · [Constant-instruction rollouts](metrics/expert-constant.json)

**Perception probes.** Frozen FP16 SmolVLM scored 6/16 on tree presence, 8/16 on table presence and 7/16 on HUD wood count. Each object test contained eight positive and eight negative examples. The inventory test used eight matched reset pairs. The model answered “no” for all table probes and “0” for 15 wood probes. Each forced choice used mean token log likelihood for the supplied candidate answers. [Screens and labels](metrics/perception-inputs/labels.json) · [Responses](metrics/partial-plan/perception.json)

**Prefix training.** The T4 generated four 128-example feature shards from 13 training seeds. Prefix lengths zero through four occurred 146, 166, 172, 18 and 10 times. Across three suffix checks the maximum change in an earlier frozen hidden state was zero. We fitted a 576×17 additive projection on CPU for 128 Adam updates. It changed 63/512 training predictions and increased training agreement from 419/512 to 456/512. These counts measure the fit on cached teacher data. [Projection audit](metrics/partial-plan/fit.json) · [Causal checks](metrics/partial-plan/suffix-checks.json)

## Matched pixel PPO objectives

On CPU we ran two fresh four-environment PPO policies for 16,384 online transitions each. The primary objective paid +1 for the native wooden pickaxe. The stage-reward run additionally paid +0.1 for first collecting wood and +0.25 for first placing a table within an episode. During sampled training the goal-only policy collected wood in 147/512 episodes, placed a table in 2/512 and crafted no wooden pickaxes. The stage-reward policy reached 231/512, 45/512 and 2/512. On the 20 greedy development episodes both scored zero pickaxes. The shaped policy collected wood twice. These short runs provide evidence of early stage learning. [Native achievements against experience](metrics/ppo/cpu-rewards.png) · [Budgets and development scores](metrics/ppo/cpu-rewards.json)

## T4 execution record

The worker returned a checkpoint after the four-environment GPU PPO run reached 21 updates (5,376 environment transitions). It failed the post-save exact-logit check. The retry places all restored arrays on the same device and tests the full runner, action predictions and maximum logit difference. We exclude the failed run from throughput comparisons. Greedy CPU evaluation of its recovered policy earned zero native wooden pickaxes on the 20 development maps.

The completed-plan and cached-feature experiments ran in FP16 on a Tesla T4 with 15,360 MiB device memory. The ledger distinguishes measured application process time, including failed attempts that reached Python, from provisioning time. The CPU VM exposed neither provider API key, so the hosted latency trial made zero requests. [Per-job revisions and compute ledger](metrics/t4-ledger.json)

**Outstanding worker runs as of 11:03 UTC.** Job 6 timed out in Colab session creation after 180 seconds. Job 7 (the 4/8/16 benchmark and subsequent Task A training) and job 8 (the model-generated schedule pair and five-map whole-episode trial) remain verified in the shared queue. The coordinator published no running job or output for either during the following half hour. Schedule switching with the frozen model and a fastest stable T4 configuration are still open checkpoint questions. Measured T4 entry-point time across returned jobs is 0.435 hours, including failed runs; RTX 5090 usage is zero. The source bundle and continuation model archive include the trained CPU controls, fitted projection and input manifests. [Archive checksums](metrics/continuation-artifacts.json)
