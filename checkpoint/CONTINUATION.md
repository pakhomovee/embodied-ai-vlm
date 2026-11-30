# Crafting checkpoint · continued experiments

Changing when the teacher gathered its final wood raised stone-pickaxe completion from **2/20 to 6/20** at matched training budgets. The SmolVLM-guided player completed **20/20** supplied-wood maps, while the planner changed its first instruction on **0/20** matched pairs. The first result connects a change in demonstrations to player performance. The second shows why planner decisions need their own score. [Training comparison](metrics/continuation-training.json) · [Planner audit](metrics/partial-plan/completed-audit.json)

## Matched decisions

**Following instructions.** On each development map we gave the expert three wood and the wooden-pickaxe goal. Starting from the identical state, previous action and random key, we ran each instruction for up to 16 native actions. The teacher verified that both achievements were reachable on all 20 maps. A branch passed when its requested achievement occurred first.

| Expert | Collect first when asked | Place first when asked | Both on the same map |
|---|---:|---:|---:|
| Original | 18/20 | 10/20 | 8/20 |
| Paired demonstrations | 12/20 | 18/20 | 10/20 |
| Paired demonstrations and an action head per instruction | 20/20 | 20/20 | 20/20 |

The two fine-tuned experts each used 744 paired training transitions from seeds 2000–2199, 300 updates and replay from the ordinary demonstrations. The last model lets the instruction change how visual features affect action scores. Its new output heads started at zero and its optimizer started fresh. [Original expert](metrics/paired-decisions.json) · [Paired training](metrics/paired-decisions-paired-expert.json) · [Instruction-specific heads](metrics/paired-decisions-gated-expert.json)

On 20 fresh confirmation seeds (5000–5019), the instruction-specific expert followed both instructions on 19/20 maps. It gathered correctly on all 20 and timed out on one placement. The frozen inventory planner chose both reset subgoals correctly on 20/20 confirmation pairs. [Confirmation traces](metrics/paired-decisions-gated-expert-confirmation.json)

**Choosing the first subgoal.** A nearest-neighbor planner fitted to the inventory-display pixels, goal IDs and six stage labels from ordinary game demonstrations chose collect wood on 20/20 empty-inventory starts and place table on 20/20 supplied starts. This tests a decision the inventory can resolve by itself. The planner cannot see trees or nearby tables. [Reset scores and expert action traces](metrics/paired-decisions-gated-expert.json)

Restricting the existing SmolVLM wood probe scores to the candidates 0 and 3 favored 0 on all 16 original frames. This reuses the original question and logits. GPU job 9 tests a freshly worded binary question, a magnified inventory crop, and subgoal selection with the true count in text on those same eight pairs. [Existing candidate scores](metrics/partial-plan/perception.json) · [Diagnostic](paired_smol.py)

**Hosted image comparison.** On seeds 3000–3004, deepseek-flash got 3/5 ordinary screens, 0/5 supplied screens and 0/5 complete pairs correct. Its answer changed on three pairs. Each of ten fresh requests contained one original 63×63 PNG, the goal and six choices. The median provider latency was 0.714 s. DeepSeek generated an answer string, whereas SmolVLM ranked the six candidates by likelihood. [Ten responses](metrics/paired-deepseek.jsonl) · [Original PNGs](metrics/perception-inputs/labels.json)

**Equal-budget schedules.** Each map received 32 planner calls and 32 native actions. Each T selected a complete subgoal. The planner is deterministic, so consecutive T calls on one frame repeat a decision. Each A used the latest subgoal and current frame. Both schedules ran to the fixed budget and scored the first native wooden-pickaxe achievement.

| Expert and starting inventory | TATA | TTAA |
|---|---:|---:|
| Paired demonstrations, zero wood | 17/20 | 17/20 |
| Paired demonstrations, three wood | 19/20 | 19/20 |
| Instruction-specific heads, zero wood | 13/20 | 15/20 |
| Instruction-specific heads, three wood | 10/20 | 17/20 |

For the instruction-specific expert on supplied starts, nine maps succeeded under both schedules, eight under TTAA alone, one under TATA alone and two under neither. Accurate reset choices can coexist with later errors. On seed 3003 the planner selected collect wood immediately after a successful placement under TATA. These results measure how frequently the expert receives a fresh whole subgoal. The frozen model’s partial-token experiment is tracked in GPU job 8. [Instruction-specific traces](metrics/paired-schedules-gated-expert.json) · [Shared-head traces](metrics/paired-schedules-paired-expert.json)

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

## One wood before and after placement

On seeds 3000–3019 the wooden-pickaxe teacher chose to collect at a one-wood reset. On the same map we started with three wood and let the teacher place a table. Placement spent two wood. From each of the 20 resulting states the game awarded the wooden-pickaxe achievement on the next teacher action. Each learned planner received the same instruction-specific action expert, replanned every action, and had 32 actions per start.

| Planner | Correct before placement | Correct after placement | Both decisions correct | Completed before / after |
|---|---:|---:|---:|---:|
| Inventory nearest neighbor | 20/20 | 0/20 | 0/20 | 11/20 · 10/20 |
| Full screen and previous action | 20/20 | 20/20 | 20/20 | 20/20 · 20/20 |

The full-screen planner is a class-balanced ridge classifier trained on wooden-goal demonstrations from training maps. It receives tile colors, subsampled HUD pixels and the previous action. Supplying the same pixel-derived count feature to both planners reproduced the table. [Matched traces](metrics/scene-pairs.json) · [Count feature available to both methods](metrics/scene-pairs-reader.json)

Previous action explained the initial switch on these pairs. With each of the 40 frames fixed, the classifier chose to gather when supplied NOOP and craft when supplied PLACE_TABLE. When the game actually executed NOOP in both scenes, wood and both teacher labels persisted on all 20 maps. Both planners then got 0/20 pairs correct. The full-screen planner still completed 15/20 post-placement episodes and the inventory planner completed 9/20. This distinguishes immediate subgoal choice from later recovery. [Fixed-frame predictions](metrics/previous-action-check.json) · [Native NOOP rollouts](metrics/scene-pairs-noop.json)

TAA and TTAA with the deterministic inventory planner produced identical planner decisions, expert actions and first-achievement steps after removing the repeated T on each unchanged frame. This held on all 40 development starts under matched randomness. Each schedule completed 15/20 ordinary starts and 17/20 supplied starts. Holding a subgoal across two actions reproduced the earlier TTAA completion counts using half the planner calls. [Schedule traces](metrics/paired-schedules-gated-expert-repeat.json)

## Frozen-model follow-up

At 12:51 UTC jobs 7, 8 and 9 were still verified, with no returned application logs or output archives. The coordinator verified one additional revision as job 10. Job 9 covers seeds 3000–3007 and its crop arm receives only the HUD. Job 10 uses seeds 3008–3019 for all reset conditions, adds the enlarged wood slot beneath the full screen, keeps the six choices and mean token log likelihood fixed, and reserves seeds 6100–6107 for a single confirmation of the selected input. Simulator counts and the crafting rule are diagnostic arms. Crop adoption requires correct count and subgoal switches on all 12 development pairs. Otherwise the run ranks deployable inputs by complete subgoal pairs, then count pairs. The prior confirmation maps play no part in selection.

The supervised template reader uses ten labeled slot images rendered on training seed 2000. It identified both halves of all eight original reset pairs. In the processor's global view, zero wood renders as a blank slot and the supplied slot contains an icon and a coarse white glyph. Independent legibility review is pending. [Empty processed crop](metrics/wood-crop-0.png) · [Supplied processed crop](metrics/wood-crop-1.png)

Job 10 also runs the selected input with the instruction-specific expert on the same one-wood pairs. For prefix scoring it uses the saved CNN and the projection trained for partial planner states. Each eligible seed from 6200–6219 must admit two different teacher first moves and both native achievement branches. The zero-, one- and two-token conditions share a frame, generated initial plan, random key and two-action budget. The zero-token condition uses the prompt's hidden state. Each branch records the decoded prefix, expert and teacher moves, resulting state and synchronized prefix latency. [Study entry point](decision_study.py) · [Worker status](../gpu-queue/status.json)

## Model identity and decision replay

On training seed 2000, tick 7, the original CNN chose LEFT. The saved projection of the frozen SmolVLM state after the teacher token “place” raised PLACE_TABLE from 7.150 to 11.029 and changed the selected move to the teacher's action. Zeroing the correction reproduced all 17 original scores exactly. The archive contains 120 newly labeled development decisions, six-way previous-action swap scores, genuine higher-resolution renderings and the model-specific queue ledger. Real-token and T4 latency measurements await worker execution. [Model manifest and results](MODEL_AUDIT.md)
