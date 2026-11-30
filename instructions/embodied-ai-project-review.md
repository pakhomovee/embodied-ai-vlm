# Embodied AI project review — learning to think before acting in Craftax

**Status as of 30 November 2026.** We built a pixel-based game agent that can use a small vision-language model to change its next action. The best replicated result so far comes from maps with a clear route to a tree. Generating a few extra instruction tokens raised wooden-pickaxe completion from 15/20 to 20/20 with one trained adapter and from 17/20 to 20/20 with another. When water blocked the direct path, all four configurations scored 0/20. On ordinary maps, extra tokens slightly reduced completion with both adapters. The evidence supports a benefit in specific settings; a general planning advantage remains an open question.

The latest figures below combine the project VM’s recorded results with a partial table supplied by the operator of the RTX 4090 VM. At that update, the manual run had reached shard 40, the 18th of 36. A final 4090 results archive was unavailable for this review. The appended reports preserve earlier checkpoints, including their contemporary “pending” entries. Use the table in this opening review for the latest reported scores.

## What we are trying to learn

Can a model learn to represent the next few useful actions in its hidden state, early enough to act before it has spelled out a whole plan? Consider an agent that needs one more wood and sees a tree across water. “Collect wood” identifies the crafting stage. “Water blocks the approach; go north around it” also specifies a useful first move. The research goal is for the model to learn from that richer short-term description and select north with little or no text generation. This requires measuring actual game outcomes, what the hidden state contributes to the action, and the time spent generating tokens.

## The game, observations and tests

We use **Craftax Classic**, a procedurally generated, tile-based survival game, with Craftax 1.7.0 in the project environment. The learned pixel agents see a local 63 × 63 RGB screen including the inventory display. They choose among 17 native actions, including moving, interacting with the tile they face, placing a table and crafting tools. After each action the simulator advances and produces a new observation. A scripted teacher can inspect simulator state to generate demonstrations and check routes. Teacher state and the teacher’s next move are available for scoring; the learned pixel agent must choose from its own inputs.

The original pilot required collecting wood and then drinking water. The main benchmark asks the agent to make a wooden pickaxe; the longer stone task adds mining and another craft. The current evaluation freezes 530 starting states across development, locked evaluation and reserved revision cases. In each matched comparison the policies use the same starting state. Wooden episodes allow up to 128 actions and stone episodes up to 256. The official final maps remain reserved.

| Setting | What changes | What it tests |
|---|---|---|
| S0, ordinary | New ordinary maps, including 50 locked wooden-task starts | Does the agent complete the recipe on fresh maps? |
| S1, inventory and table | Zero versus three wood, or one wood with an empty space versus a nearby table | Does the next decision use the visible inventory and scene? |
| S2, immediate barrier | Same goal and two starting wood, with a clear approach or visible water blocking it | Can the agent choose an initial detour? |
| S3, open route and dead end | One route permits passage; its paired layout requires retreat after seeing an obstruction | Can the agent change course when new evidence appears? |
| S4, stone | Longer crafting sequence | Where does progress stop on a more demanding task? |

## Models and what each comparison means

| Name in the reports | What runs |
|---|---|
| B1 | A feed-forward convolutional neural network (CNN) trained to imitate the teacher from pixels. It also receives the goal and previous action. |
| B2 | A pixel imitation policy with a gated recurrent unit (GRU) for memory. |
| B3 and B2-count | B1 and B2 with a learned correction conditioned on the wood count read from the screen. The reader recognizes counts 0–3 and can return “unknown.” |
| B4 | **HuggingFaceTB/SmolVLM-256M-Instruct** plus the original pixel CNN. A learned 576 × 17 matrix projects the language model’s hidden state into corrections to the CNN’s action scores. B4 uses the state after reading the current prompt, called h0. |
| M | The same adapted SmolVLM, CNN and action projection as B4 for a given adapter. It consumes generated tokens before projecting the resulting hidden state into action scores. |
| 37 and 91 | Two independently fitted LoRA adapters and their respective action projections, sharing the same pretrained SmolVLM and base CNN. |
| PPO baselines | A locally trained pixel reinforcement-learning baseline and a separate released symbolic Craftax Classic PPO-RNN expert. The public expert has a survival objective and one billion training steps. Its matched evaluation is pending. |
| Hosted probes | DeepSeek’s `deepseek-flash` was tested on matched image decisions. `gpt-4.1-mini` was specified in the initial pilot; the pilot recorded no live OpenAI run. Neither is the backbone of the 4090 experiment. |

**How an M decision works.** SmolVLM generates an initial recipe of up to 32 tokens. Before each move it sees the latest frame, pixel-derived wood count, previous move and initial plan. The prompt asks for a two-word instruction. The primary schedule allows up to three, three and one new tokens before successive actions, then repeats. Each instruction starts afresh from the new observation. The action is the highest-scoring native action after adding the hidden-state correction to the CNN scores. B4 uses the same initial plan and inputs with zero newly generated instruction tokens per move. The comparison therefore isolates the incremental effect of short-token generation within each adapter.

**What training supplied.** The schedule experiment used 378 demonstration segments and 480 supervised updates per adapter. Rank-8 LoRA modified the query and value projections in the final 12 language layers. Each action projection was then fitted using teacher actions and hidden states from teacher and model-generated prefixes. The short language targets were “collect wood,” “place table,” and “craft tool.” A northward detour and an eastward direct approach can share the same language target even though their teacher actions differ. The frozen weights and data used in this evaluation predate the proposed route-aware training experiment.

## How the evidence developed

1. **Reproduced the pilot.** Regenerated all 1,100 training decisions and matched the reference replay. On 20 wood-then-water development maps the teacher completed 20, the pixel imitation player one and the random player one. A replay showed the pixel player repeatedly interacting with grass. This established a working observation, action and scoring pipeline.
2. **Built a stronger crafting benchmark.** Collected 7,603 teacher transitions across 200 training maps per task. On early development maps the teacher made both kinds of tool on 20/20; the CNN made wooden tools on 15/20 and stone tools on 0/20. Corrective demonstrations helped wood completion in one experiment but hurt stone progress. Changing when the teacher collected the final wood improved stone completion from 2/20 to 6/20 at matched training budgets.
3. **Tested what the planner could perceive.** The frozen model struggled with small inventory changes. Its first instruction failed to switch on all 20 matched ordinary/supplied pairs in one experiment, even while the combined player completed the supplied task on 20/20. A later hosted DeepSeek probe scored 3/5 ordinary and 0/5 supplied decisions. A pixel-based wood reader gave the controller a verifiable inventory input. Separate audits confirmed numerically that a projected SmolVLM state could change a concrete CNN action.
4. **Trained and tested short-token schedules.** Both adapted models generated the target remaining plan and short instruction on 34/48 fresh decisions. The first small closed-loop comparison had identical success across the main variants, 3/4 ordinary and 4/4 supplied starts. Those results motivated the larger matched-map evaluation.
5. **Measured inference as well as success.** The project logs image processing, vision, prompt processing, token decoding and action timing. A CPU replay reproduced a 7.18-second JAX recompilation when the inventory scalar type changed; the current runner warms up each setting. The timing comparison includes serial and overlapped execution. The final 4090 timing results were unavailable; device-hours and latency should be reported by hardware model.

## Latest closed-loop comparison

Each cell counts completed wooden pickaxes on matched starts. B4 and M share the adapter indicated in their column. The 37 ordinary result combines 40 earlier T4 maps (35 B4 successes, 33 M) with the remaining 10 on the 4090 (7 B4, 8 M). Other language results in the table come from the operator’s partial 4090 summary. “Pending” means the supplied summary did not include that comparison.

| Setting | Maps per cell | B4, 37 | M, 37 | B4, 91 | M, 91 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 50 | 42 | 41 | 45 | 43 |
| Zero starting wood | 20 | 15 | 18 | 16 | 17 |
| Three starting wood | 20 | 20 | 20 | 20 | 20 |
| One wood, empty | 20 | 17 | 17 | 18 | 17 |
| One wood, table | 20 | 20 | 20 | 20 | 20 |
| Clear approach | 20 | 15 | 20 | 17 | 20 |
| Visible barrier | 20 | 0 | 0 | 0 | 0 |
| Open route | 20 | 5 | 10 | Pending | Pending |
| Dead end | 20 | 0 | 0 | Pending | Pending |

On clear approaches, M gained five successes with adapter 37 and three with adapter 91, with zero losses in either comparison. The adapters were evaluated on the same maps, so these are two model fits on 20 clear maps. The pixel baselines provide important context. B1, B2 and B3 scored 40/50, 38/50 and 44/50 respectively on ordinary maps. B3 alone reached 19/20 on clear approaches and 0/20 on barriers. Thus the clear-route gain over B4 is reproducible, while the simpler count-conditioned CNN already solves nearly all clear cases. Ceiling performance on supplied-wood and table-present cases leaves little opportunity to distinguish the models. On the locked stone task, B1 and B2 each made 4/20 stone tools and the separately trained stone CNN made 2/20.

**One paired replay.** On seed 430000, M37 produced the same sensible recipe on both layouts. On the clear map it went right twice, collected wood, placed a table and crafted in five actions. On the barrier map it generated “collect wood” before each of the first two moves and interacted twice without advancing. A one-token “collect” preceded a blocked rightward move. It timed out at 128 actions. The teacher’s successful route began by going up. This locates a mismatch between instruction, scene and movement in this replay. Aggregate failure counts cannot distinguish how much comes from visual perception, the short plan or its action projection.

## Compute, reproducibility and operational status

- The project VM runs CPU evaluation and assembles reports. A Google Colab NVIDIA T4 queue ran training and early language evaluations. Five shards of the overnight comparison returned results (17 and 19–22); job 18 separately failed transferring its output.
- Colab subsequently returned “Service Unavailable” on 35 consecutive T4 allocation requests. The provider response did not establish quota exhaustion. The remaining two requests were cancelled. A persistent limit now pauses this queue after five consecutive allocation failures.
- A portable Git bundle transferred the checkpoint and outstanding configurations to a Linux RTX 4090 VM. The manual runner verifies frozen inputs and runs 20 locked evaluation shards, 12 development shards, three schedule controls and one timing profile. A revision fit and reserved-map confirmation follow the frozen comparison. Individual episode files and completed-shard markers support resuming.
- Manual-run support records the actual GPU model. A subsequent fix loads the DeepSeek relay only when that provider is used, which allowed the local benchmark to start on the operator’s Python build. The operator resolved a Hugging Face model-access issue. The last locally checked code commit was `ba2b552`.
- Still outstanding in the evidence available for this review: the complete 4090 archive, final paired intervals and timing, reserved-map revision outcomes, and matched public symbolic PPO results. The public reference’s checkpoint download had been blocked on the project VM.

## Data for the next experiment

We identified **CrafterDojo’s CrafterPlay and CrafterCaption** as a practical first source of richer supervision. Its Craftax Classic expert trajectories contain aligned pre-action frames, native actions, simulator states and short captioned clips. The raw captions are rule-based behavior descriptions. The public sample’s Gatherer episode 00000 begins with overlapping events labeled “obtain sapling,” “place sapling on grass,” and “obtain tree.” We prepared an offline caption renderer, and the source video, caption file and captioned MP4 are present in the instructions directory. Dataset identifier: Harvard Dataverse DOI `10.7910/DVN/KS1IAJ`.

**Proposed comparison, still untrained.** Use matched training data and budgets to compare action supervision alone with action plus short-caption supervision. Use the pre-action frame as input, align the caption to upcoming teacher actions, and split by episode to keep overlapping windows together. Evaluate hidden states before decoding, after one token and after three tokens. Score the immediate move, whole-task completion and runtime on reserved maps. The released captions are retrospective clip labels; a caption about an event can describe information that only becomes clear later in the clip. This makes temporal alignment a substantive part of the experiment. The team judged existing data sufficient for the first pass. GPT-generated scene descriptions or extra teacher-derived detour labels remain options if the available captions prove too coarse.

## Archived reports in full text

The following are chronological project records. Report text and numeric tables are reproduced inline. Original link labels are retained as text and image references are represented by their captions. Dates, budgets, “pending” entries, recommendations and references to subsequent work reflect each report’s checkpoint.

---

## Record 1 · results.md

### First CPU checkpoint

On the 20 development maps, the teacher completed the ordered task every time. The ordinary pixel player completed it once, as did the uniform random player. Supplying the correct subgoal yielded zero completions in this fit.

#### Machine and protocol

The VM ran Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic x86_64, with three available AMD EPYC-Rome logical CPUs (affinity 0–2) and 7.75 GiB visible RAM. JAX used the CPU backend, and OpenBLAS used one thread. The system interpreter was Python 3.14.4. The project-local environment used it because 3.12 was absent and the standalone interpreter download was blocked. Craftax 1.7.0, JAX and jaxlib 0.12.1, NumPy 2.5.5 and all other package pins installed unchanged. The dependency check passed. Requirements

On seed 1000, DOWN changed the 63×63 RGB frame while both achievement flags stayed false. DO then set the wood flag alone. Continuing the teacher episode produced LEFT, UP, UP, UP, DO and a successful drink on turn 7. The seven pre-action frames and final frame matched the supplied replay pixel for pixel. First frame · After DOWN · Smoke scores · Teacher GIF

Training seeds 0–99 yielded 100 successful teacher demonstrations and 1,100 decisions. Every regenerated RGB frame, action, phase, seed and turn index matched the supplied arrays. Both classifiers were fitted afresh. All policies used evaluation seeds 1000–1019 and a 48-action limit. Reserve new seeds for final evaluation. Regenerated training data and fits · Original pilot logs

| Method and raw logs | Wood first | Completed both |
|---|---:|---:|
| Scripted teacher (full map) | 20/20 | 20/20 |
| Uniform random | 11/20 | 1/20 |
| Pixel imitation | 6/20 | 1/20 |
| Pixel imitation + simulator-supplied subgoal | 5/20 | 0/20 |

Wood first counts episodes that collected wood before any drink, including those that later timed out. Completed both requires a subsequent drink. Every per-seed outcome, episode length and action sequence matched the supplied pilot despite the Python change.

#### One failure on seed 1000

The pixel player moved LEFT, then UP. From turns 3 through 39 it pressed DO 37 times at position (row 31, column 31), facing **grass** to the north. It moved UP on turns 40 and 41 and pressed DO facing water on turn 42. The episode ended water-first with no wood. Facing and tile labels were recorded after each decision from the pre-step state. Failure GIF · First repeated DO · Turn log · Episode scores

One possible explanation is that similar-looking frames plus the same previous action kept producing the same prediction. The run shows the repeated choice and its consequence. It does not establish which input feature drove the classifier.

**Recommended next experiment.** Test just “collect wood” with the current pixel player on the same 20 development maps for up to 48 actions. Score three successive events using the simulator offline — standing beside a tree, facing it, and pressing DO while facing it. Report the number of maps reaching each event, plus steps to collection. The first large drop identifies whether to work on approach, orientation or interaction before investing in the planner.

#### Hosted inference

Ten teacher frames were selected with sampling seed 42 from the regenerated archive. The manifest records their order, previous actions and native RGB hashes. Both adapters send the same 189×189 PNG content and prompt for each selected frame. Matched frame manifest

| Provider and requested model | A · median / first call / valid replies | B · seed 1000, up to 12 actions | Reason |
|---|---|---|---|
| OpenAI · gpt-4.1-mini | not run | not run | OPENAI_API_KEY absent |
| DeepSeek · deepseek-flash, thinking disabled | not run | not run | DEEPSEEK_API_KEY absent |

Zero hosted requests were made. Model availability, image acceptance, returned model names, latency and live play remain unverified for both providers. No model was substituted. The README gives separate commands for each of the four runs. Benchmark commands and timing definitions

Offline adapter checks confirmed that both providers receive identical image and text payloads for all ten manifest entries. With local response fixtures, a valid DOWN advanced the live game, and a subsequent invalid reply or timeout stopped it after one applied action. These checks used no provider service.

---

## Record 2 · checkpoint/REPORT.md

### Initial CPU checkpoint · development maps

The subsequent CPU and T4 experiments are recorded in the continued checkpoint. GPU accounting below is historical to this CPU-only run.

#### Native crafting

Each cell counts distinct maps out of the same 20. All policies act in closed loop. On A, both table placement and wood-tool completion are reported. The three intermediate columns on B distinguish finding resources from finishing the longer recipe.

| Policy | A wood | A table | A tool | B wood | B table | B wood tool | B stone | B stone tool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scripted teacher | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| CNN | 20 | 15 | 15 | 20 | 14 | 14 | 5 | 0 |
| CNN + GRU | 17 | 4 | 4 | 17 | 5 | 5 | 1 | 0 |
| CNN + teacher-only fine-tune | 20 | 15 | 15 | 20 | 15 | 15 | 9 | 2 |
| CNN + recovery fine-tune | 20 | 18 | 18 | 20 | 18 | 16 | 0 | 0 |
| Expert + correct subgoal | 20 | 14 | 14 | 20 | 12 | 12 | 7 | 1 |
| Same expert + timed recipe | 20 | 14 | 14 | 20 | 14 | 14 | 5 | 0 |
| A-trained CPU PPO (B transfer) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The feed-forward CNN reached a table and crafted the tool on 15 wooden-task maps. The GRU learned the wooden craft label on all 40 held-out teacher decisions at that stage, yet reached a table on only four wooden-task maps in live play. At these training budgets, adding memory did not improve navigation.

Training used 200 ordinary-start maps per native task, with 200/200 teacher completions on each. The teacher generated 2,321 A decisions and 5,282 B decisions. Four train shards hold 7,603 transitions in 5,120,266 bytes. The single generator peaked at 636 MiB RSS and recorded 50.3 GiB free. The dev shard holds 719 decisions including C. The teacher’s longest dev demonstrations took 15 actions for A and 34 for B. We set policy limits to 32 and 72. Final-test maps were reserved.

The training labels included 400 placements, 400 wooden crafts and 200 stone crafts. Overfitting 64 examples reached 62/64 after 180 updates and 64/64 after resuming to 360 updates. Reload reproduced the CNN, GRU and expert predictions exactly on the first 64 decisions. The wood-then-water teacher regression was repeated on seeds 1000–1019 and completed 20/20. The historical linear player scored 1/20. Regression · Pilot measurements

#### Correct subgoals and the paired scene

The oracle supplied the current teacher stage every fourth action. The same expert with a fixed timed recipe received the same input format on the same turns. Correct subgoals alone produced 14/20 wooden and 1/20 stone tools. The recipe produced 14/20 and 0/20. One stone completion is too little evidence to assign the main limitation to planning. The frozen visual-language comparison is pending.

Task C supplied three visible wood on each paired reset. On seed 3000 exactly 31 native RGB pixels changed, all in the HUD (x=35–40, y=49–54). Across 20 pairs the teacher selected gather on every ordinary start and place on every supplied start. The recipe selected gather on both versions. Paired screenshots

| Paired C only | Wooden tools / 20 |
|---|---:|
| Teacher | 20 |
| CNN | 19 |
| CNN + GRU | 18 |
| CNN + teacher-only fine-tune | 19 |
| CNN + recovery fine-tune | 19 |
| Expert + correct subgoal | 20 |
| Same expert + timed recipe | 19 |

#### First errors and corrective experiment

On ordinary teacher states the CNN matched 561/676 actions (83.0%). Agreement on the learner’s own states was 49.4% on A and 20.9% on B. A different move can still lead to success, so disagreement alone does not establish a failure. All five wooden-task failures collected wood and never placed a table. The following traces locate the diversion and the behavior that persisted. Replay contact sheet · Per-turn actions and oracle labels

| Seed | First diversion and consequence |
|---:|---|
| 3000 | Turn 8 moved DOWN instead of LEFT while still gathering. Turns 9–32 attempted wooden crafting with no table. |
| 3003 | Turn 3 moved LEFT away from the teacher’s route to the next tree. From turn 10 it repeated DO for 23 turns. |
| 3009 | Turn 3 continued RIGHT after the first tree. From turn 6 it attempted the wooden craft 27 times. |
| 3012 | Turn 7 continued UP after two wood. It alternated extended runs of premature crafting and DO. |
| 3017 | Turn 7 continued UP instead of turning LEFT to gather. It repeated UP through the limit. |

Starting from the same CNN, we sampled eight frames per task and seed on 64 training maps. The recovery arm followed the learner and obtained privileged teacher labels. The control followed the teacher. Both received 1,024 examples, four epochs and 64 additional Adam updates. Recovery improved A to 18/20 from the control’s 15/20, but reached stone on 0/20 B maps versus 9/20 for the control. The control crafted two stone tools. This tradeoff argues against replacing the baseline with recovery-only fine-tuning.

#### Held-out actions and training budgets

Cross-entropy and stage accuracies below are evaluated on ordinary teacher trajectories (676 decisions). For the expert these offline scores use periodic oracle labels in both rows. The online recipe comparison above uses its actual timed recipe.

| Policy | CE | Gather | Place | Wood craft | Mine | Return | Stone craft |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | 0.470 | 373/428 | 35/42 | 39/40 | 64/94 | 39/52 | 11/20 |
| CNN + GRU | 0.762 | 260/428 | 42/42 | 40/40 | 72/94 | 43/52 | 18/20 |
| CNN + teacher-only fine-tune | 0.528 | 361/428 | 41/42 | 40/40 | 60/94 | 36/52 | 14/20 |
| CNN + recovery fine-tune | 0.923 | 325/428 | 42/42 | 34/40 | 33/94 | 30/52 | 0/20 |
| Expert + correct subgoal | 0.481 | 378/428 | 31/42 | 40/40 | 64/94 | 44/52 | 9/20 |
| Same expert + timed recipe | 0.481 | 378/428 | 31/42 | 40/40 | 64/94 | 44/52 | 9/20 |

| CPU fit | Epochs | Updates in fit | Wall seconds |
|---|---:|---:|---:|
| CNN | 6 | 714 | 212.6 |
| CNN + GRU | 6 | 444 | 581.1 |
| CNN + teacher-only fine-tune | 4 | 64 | 34.5 |
| CNN + recovery fine-tune | 4 | 64 | 34.4 |
| Expert + correct subgoal | 6 | 714 | 281.9 |

#### PPO, scheduling and compute

Task A PPO trained online on 2,304 transitions with the sparse native-achievement objective. It earned 0 wooden pickaxes in 72 completed training episodes. Its saved runner resumed with optimizer, batched game states and random key. The first CPU smoke compiled in 29.7 s, warmed in 7.2 s, and timed 256 transitions at 30.2 transitions/s (peak RSS 1135 MiB). Concurrent CPU jobs and a single-core affinity on the resumed run make these unsuitable for choosing a GPU batch size. PPO training curve · Block timings

The T4 smoke, 4/8/16 throughput comparison, frozen SmolVLM perception test, completed-instruction comparison and partial-plan scheduling traces await the host runtime. A CPU wiring test exercised both schedules from identical pixels, with the trained CNN driving four real actions in each trace. It used deterministic token fixtures and a zero projection. Model-generated partial-plan behavior and inference overlap remain unmeasured. Fixture event log

Neither provider API key was exposed, so there were zero paid calls and no latency measurement. T4 use **0 GPU-hours**. RTX 5090 use **0 GPU-hours**.

Task definitions, visible inputs and action map · CPU and Colab commands · Training manifest · Development manifest

---

## Record 3 · checkpoint/CONTINUATION.md

### Crafting checkpoint · continued experiments

Changing when the teacher gathered its final wood raised stone-pickaxe completion from **2/20 to 6/20** at matched training budgets. The SmolVLM-guided player completed **20/20** supplied-wood maps, while the planner changed its first instruction on **0/20** matched pairs. The first result connects a change in demonstrations to player performance. The second shows why planner decisions need their own score. Training comparison · Planner audit

#### Matched decisions

**Following instructions.** On each development map we gave the expert three wood and the wooden-pickaxe goal. Starting from the identical state, previous action and random key, we ran each instruction for up to 16 native actions. The teacher verified that both achievements were reachable on all 20 maps. A branch passed when its requested achievement occurred first.

| Expert | Collect first when asked | Place first when asked | Both on the same map |
|---|---:|---:|---:|
| Original | 18/20 | 10/20 | 8/20 |
| Paired demonstrations | 12/20 | 18/20 | 10/20 |
| Paired demonstrations and an action head per instruction | 20/20 | 20/20 | 20/20 |

The two fine-tuned experts each used 744 paired training transitions from seeds 2000–2199, 300 updates and replay from the ordinary demonstrations. The last model lets the instruction change how visual features affect action scores. Its new output heads started at zero and its optimizer started fresh. Original expert · Paired training · Instruction-specific heads

On 20 fresh confirmation seeds (5000–5019), the instruction-specific expert followed both instructions on 19/20 maps. It gathered correctly on all 20 and timed out on one placement. The frozen inventory planner chose both reset subgoals correctly on 20/20 confirmation pairs. Confirmation traces

**Choosing the first subgoal.** A nearest-neighbor planner fitted to the inventory-display pixels, goal IDs and six stage labels from ordinary game demonstrations chose collect wood on 20/20 empty-inventory starts and place table on 20/20 supplied starts. This tests a decision the inventory can resolve by itself. The planner cannot see trees or nearby tables. Reset scores and expert action traces

Restricting the existing SmolVLM wood probe scores to the candidates 0 and 3 favored 0 on all 16 original frames. This reuses the original question and logits. GPU job 9 tests a freshly worded binary question, a magnified inventory crop, and subgoal selection with the true count in text on those same eight pairs. Existing candidate scores · Diagnostic

**Hosted image comparison.** On seeds 3000–3004, deepseek-flash got 3/5 ordinary screens, 0/5 supplied screens and 0/5 complete pairs correct. Its answer changed on three pairs. Each of ten fresh requests contained one original 63×63 PNG, the goal and six choices. The median provider latency was 0.714 s. DeepSeek generated an answer string, whereas SmolVLM ranked the six candidates by likelihood. Ten responses · Original PNGs

**Equal-budget schedules.** Each map received 32 planner calls and 32 native actions. Each T selected a complete subgoal. The planner is deterministic, so consecutive T calls on one frame repeat a decision. Each A used the latest subgoal and current frame. Both schedules ran to the fixed budget and scored the first native wooden-pickaxe achievement.

| Expert and starting inventory | TATA | TTAA |
|---|---:|---:|
| Paired demonstrations, zero wood | 17/20 | 17/20 |
| Paired demonstrations, three wood | 19/20 | 19/20 |
| Instruction-specific heads, zero wood | 13/20 | 15/20 |
| Instruction-specific heads, three wood | 10/20 | 17/20 |

For the instruction-specific expert on supplied starts, nine maps succeeded under both schedules, eight under TTAA alone, one under TATA alone and two under neither. Accurate reset choices can coexist with later errors. On seed 3003 the planner selected collect wood immediately after a successful placement under TATA. These results measure how frequently the expert receives a fresh whole subgoal. The frozen model’s partial-token experiment is tracked in GPU job 8. Instruction-specific traces · Shared-head traces

#### Closed-loop behavior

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

**Rare actions.** At the same 714 updates and 7,603 available demonstrated moves, equalizing stage frequency raised teacher-state stone-craft accuracy from 11/20 to 18/20. It produced zero stone tools on rollout. Eight of the nine stone-mining episodes subsequently needed another wood, and the ninth needed to return to the table. The policy never reached a craft-ready state. Per-turn labels

**Correct subgoals.** Matching the four-action instruction cadence during training raised the oracle expert from 14 to 17 wooden tools and from one to two stone tools. Only seed 3017 changed wooden completion between the cadence-matched oracle and recipe. The two modes succeeded on identical stone maps and identical supplied-wood maps. All four expert comparisons used six epochs, Adam 0.001 and the same teacher examples. Oracle · Fixed recipe

**Recovering after mining.** We changed the order of a competent teacher’s ordinary-start demonstration. The control reserved the final wood before mining (128/128 training successes). The alternative mined first and then gathered the missing wood (127/128). Of 1,024 sampled late decisions, 345 in the alternative required gathering, compared with zero in the control. Both CNNs also saw the same 1,024 replay examples and took 128 additional updates. The alternative earned the native stone achievement on six maps, the control on two. They shared one successful map. Per-seed measurements and training budgets

The GRU continuation reuses the six-epoch checkpoint and receives four further passes over the same examples. Its ten-epoch result has a larger imitation budget. The original six-epoch comparison remains in the table.

Original checkpoint · Task and observation definitions


#### Frozen planner versus correct instructions

The same frozen action expert received a completed instruction every four actions. Across ordinary wooden maps it succeeded on 16/20 with SmolVLM, 14/20 with the oracle, and 14/20 with the fixed recipe. Across stone maps the counts were 0/20, 1/20, and 0/20. The planner-driven expert mined stone on 8/20 maps. Correcting the subgoal by itself produced little improvement for this checkpoint.

The frozen planner often supplied an inappropriate instruction. It matched the teacher on 10/475 update decisions. At reset it selected one of the two tool-crafting instructions on every map. On all 20 scene pairs it gave the same first instruction before and after the three wood appeared. The expert nevertheless completed 20/20 supplied-wood episodes. Paired completion alone would have credited the planner for scene sensitivity it did not exhibit. We reconstructed all 60 episodes on CPU and verified every action-time RGB hash before assigning teacher labels. Completed instructions · Frame and subgoal audit

On the 1,844 frames actually visited by this planner, we reproduced all 1,844 executed actions with the saved expert. Holding frame, goal and previous action fixed, all six possible instructions produced the same action on 1,352 frames (73.3%). Substituting the periodic oracle instruction changed 383 actions and raised agreement with the teacher’s immediate action from 453/1,844 to 681/1,844. A live control that repeated the requested tool’s craft instruction throughout scored 15/20 wood, 0/20 stone and 20/20 supplied wood. These measurements explain how a weak stage selector can retain wooden-tool completion. Same-frame counterfactuals · Constant-instruction rollouts

**Perception probes.** Frozen FP16 SmolVLM scored 6/16 on tree presence, 8/16 on table presence and 7/16 on HUD wood count. Each object test contained eight positive and eight negative examples. The inventory test used eight matched reset pairs. The model answered “no” for all table probes and “0” for 15 wood probes. Each forced choice used mean token log likelihood for the supplied candidate answers. Screens and labels · Responses

**Prefix training.** The T4 generated four 128-example feature shards from 13 training seeds. Prefix lengths zero through four occurred 146, 166, 172, 18 and 10 times. Across three suffix checks the maximum change in an earlier frozen hidden state was zero. We fitted a 576×17 additive projection on CPU for 128 Adam updates. It changed 63/512 training predictions and increased training agreement from 419/512 to 456/512. These counts measure the fit on cached teacher data. Projection audit · Causal checks

#### Matched pixel PPO objectives

On CPU we ran two fresh four-environment PPO policies for 16,384 online transitions each. The primary objective paid +1 for the native wooden pickaxe. The stage-reward run additionally paid +0.1 for first collecting wood and +0.25 for first placing a table within an episode. During sampled training the goal-only policy collected wood in 147/512 episodes, placed a table in 2/512 and crafted no wooden pickaxes. The stage-reward policy reached 231/512, 45/512 and 2/512. On the 20 greedy development episodes both scored zero pickaxes. The shaped policy collected wood twice. These short runs provide evidence of early stage learning. Native achievements against experience · Budgets and development scores

#### T4 execution record

The worker returned a checkpoint after the four-environment GPU PPO run reached 21 updates (5,376 environment transitions). It failed the post-save exact-logit check. The retry places all restored arrays on the same device and tests the full runner, action predictions and maximum logit difference. We exclude the failed run from throughput comparisons. Greedy CPU evaluation of its recovered policy earned zero native wooden pickaxes on the 20 development maps.

The completed-plan and cached-feature experiments ran in FP16 on a Tesla T4 with 15,360 MiB device memory. The ledger distinguishes measured application process time, including failed attempts that reached Python, from provisioning time. The CPU VM exposed neither provider API key, so the hosted latency trial made zero requests. Per-job revisions and compute ledger

**Outstanding worker runs as of 11:03 UTC.** Job 6 timed out in Colab session creation after 180 seconds. Job 7 (the 4/8/16 benchmark and subsequent Task A training) and job 8 (the model-generated schedule pair and five-map whole-episode trial) remain verified in the shared queue. The coordinator published no running job or output for either during the following half hour. Schedule switching with the frozen model and a fastest stable T4 configuration are still open checkpoint questions. Measured T4 entry-point time across returned jobs is 0.435 hours, including failed runs; RTX 5090 usage is zero. The source bundle and continuation model archive include the trained CPU controls, fitted projection and input manifests. Archive checksums

#### One wood before and after placement

On seeds 3000–3019 the wooden-pickaxe teacher chose to collect at a one-wood reset. On the same map we started with three wood and let the teacher place a table. Placement spent two wood. From each of the 20 resulting states the game awarded the wooden-pickaxe achievement on the next teacher action. Each learned planner received the same instruction-specific action expert, replanned every action, and had 32 actions per start.

| Planner | Correct before placement | Correct after placement | Both decisions correct | Completed before / after |
|---|---:|---:|---:|---:|
| Inventory nearest neighbor | 20/20 | 0/20 | 0/20 | 11/20 · 10/20 |
| Full screen and previous action | 20/20 | 20/20 | 20/20 | 20/20 · 20/20 |

The full-screen planner is a class-balanced ridge classifier trained on wooden-goal demonstrations from training maps. It receives tile colors, subsampled HUD pixels and the previous action. Supplying the same pixel-derived count feature to both planners reproduced the table. Matched traces · Count feature available to both methods

Previous action explained the initial switch on these pairs. With each of the 40 frames fixed, the classifier chose to gather when supplied NOOP and craft when supplied PLACE_TABLE. When the game actually executed NOOP in both scenes, wood and both teacher labels persisted on all 20 maps. Both planners then got 0/20 pairs correct. The full-screen planner still completed 15/20 post-placement episodes and the inventory planner completed 9/20. This distinguishes immediate subgoal choice from later recovery. Fixed-frame predictions · Native NOOP rollouts

TAA and TTAA with the deterministic inventory planner produced identical planner decisions, expert actions and first-achievement steps after removing the repeated T on each unchanged frame. This held on all 40 development starts under matched randomness. Each schedule completed 15/20 ordinary starts and 17/20 supplied starts. Holding a subgoal across two actions reproduced the earlier TTAA completion counts using half the planner calls. Schedule traces

#### Frozen-model follow-up

At 12:51 UTC jobs 7, 8 and 9 were still verified, with no returned application logs or output archives. The coordinator verified one additional revision as job 10. Job 9 covers seeds 3000–3007 and its crop arm receives only the HUD. Job 10 uses seeds 3008–3019 for all reset conditions, adds the enlarged wood slot beneath the full screen, keeps the six choices and mean token log likelihood fixed, and reserves seeds 6100–6107 for a single confirmation of the selected input. Simulator counts and the crafting rule are diagnostic arms. Crop adoption requires correct count and subgoal switches on all 12 development pairs. Otherwise the run ranks deployable inputs by complete subgoal pairs, then count pairs. The prior confirmation maps play no part in selection.

The supervised template reader uses ten labeled slot images rendered on training seed 2000. It identified both halves of all eight original reset pairs. In the processor's global view, zero wood renders as a blank slot and the supplied slot contains an icon and a coarse white glyph. Independent legibility review is pending. Empty processed crop · Supplied processed crop

Job 10 also runs the selected input with the instruction-specific expert on the same one-wood pairs. For prefix scoring it uses the saved CNN and the projection trained for partial planner states. Each eligible seed from 6200–6219 must admit two different teacher first moves and both native achievement branches. The zero-, one- and two-token conditions share a frame, generated initial plan, random key and two-action budget. The zero-token condition uses the prompt's hidden state. Each branch records the decoded prefix, expert and teacher moves, resulting state and synchronized prefix latency. Study entry point · Worker status

#### Model identity and decision replay

On training seed 2000, tick 7, the original CNN chose LEFT. The saved projection of the frozen SmolVLM state after the teacher token “place” raised PLACE_TABLE from 7.150 to 11.029 and changed the selected move to the teacher's action. Zeroing the correction reproduced all 17 original scores exactly. The archive contains 120 newly labeled development decisions, six-way previous-action swap scores, genuine higher-resolution renderings and the model-specific queue ledger. Real-token and T4 latency measurements await worker execution. Model manifest and results

---

## Record 4 · checkpoint/MODEL_AUDIT.md

### Which model chose the Craftax action?

On one cached training frame the original pixel CNN chose to move left. Adding the saved correction from SmolVLM changed its choice to placing a table, which was the teacher's move. The token was supplied by the teacher. In the native seed 3000 replay, the first generated token preserved the CNN’s correct placement. A second token on the same frame changed the action to RIGHT. The five ordinary wooden-pickaxe episode outcomes agreed with the CNN alone, map for map. Returned replay

#### Model manifest

| System | What enters and leaves it | Evidence and role |
|---|---|---|
| Frozen SmolVLM-256M-Instruct | One current RGB image and a chat prompt. Scores supplied strings by mean token log likelihood, or greedily generates new tokens. | Source and returned job 5 traces identify HuggingFaceTB/SmolVLM-256M-Instruct at d039ab0d4b9311b617e8ffec1d06c8464364aeb3. The processor is pinned to the same revision. Cached config identifies Idefics3ForConditionalGeneration, 30 language layers, width 576, and Idefics3Processor. Job 3 used FP16 on T4. No backbone mismatch found. |
| Original pixel CNN | Normalizes RGB by 255, encodes it with three convolution layers, adds the goal and previous executed action, and scores 17 moves. | cnn/state.msgpack, SHA-256 beginning bb78fd03e4da. Used for the partial-token controller and its zero-correction control. |
| SmolVLM + original CNN + projection | Adds a correction to those 17 raw scores, then chooses the largest. | The correction is the final language-layer vector at the last consumed token, cast to FP32 and multiplied by a 576 × 17 matrix. No additional bias, normalization, temperature or multiplier. Projection SHA-256 begins d1ec4870e2f6. Job 3 returned cached training vectors. Its GPU fit failed. The subsequent CPU fit produced the matrix shipped in jobs 8 and 10. |
| Original subgoal-conditioned expert | RGB, goal, previous move and a discrete stage ID enter a shared policy. | expert/state.msgpack, 292e0dae83d6. Job 5 ran the completed-plan comparison with this checkpoint. SmolVLM chose a complete instruction every four actions. The expert completed 16/20 ordinary wood goals, 0/20 stone goals and 20/20 supplied-wood goals. |
| Instruction-specific action expert | Uses the stage ID to select a learned head that adjusts the shared action scores. | gated-expert/state.msgpack, 18318ed4de5a. Followed both discrete instructions on 19/20 previous confirmation maps. |
| Inventory nearest-neighbor planner + instruction-specific expert | Votes over training HUD pixels and goal for one of six stages. The expert executes the stage. | Retrieved the gated run explicitly. The paired-schedule command defaults to paired-expert. After removing each repeated T, all 40 TAA/TTAA traces agreed, including first achievement step. Both completed 15/20 ordinary and 17/20 supplied starts. |
| Full-screen and previous-action stage planner | A weighted ridge fit on wooden-goal demonstrations scores six stages using tile colors, sampled HUD and the previous action. | Earlier code refit the weights in memory for each run. We reconstructed them from the checksummed train shards with the original feature builder and archived the fit. Its six scores are independent of the language model. |
| Pixel-template inventory reader | Matches one 7 × 7 HUD slot against ten labeled renderings from training seed 2000. | Read counts zero through three correctly on all 242 frames of 20 development teacher episodes. Job 12 audits the same reader during learner rollouts. |

A *score* here is a number used to rank choices. The largest wins. A *stage* such as gathering wood can require several different moves. A *token* is one piece of text and can be smaller than a word. Full component hashes, submitted entry points, processor settings and the archived ridge weights are available in the checkpoint. Submitted revisions · Processor manifest · Ridge weights

#### Numerical decision trace

| Map, goal, tick | Previous move and teacher | Last token and vector | Original CNN top three | Corrections for those moves | Combined top three and dispatch |
|---|---|---|---|---|---|
| Training 2000, wooden pickaxe, 7 | DO → PLACE_TABLE | Teacher stage “place table”, prefix index 1, token 2361 “place”, final layer (576,) | LEFT 7.229, PLACE_TABLE 7.150, RIGHT 5.249 | LEFT −0.801, PLACE_TABLE +3.880, RIGHT −0.580 | **PLACE_TABLE 11.029**, LEFT 6.429, RIGHT 4.670 |

The saved RGB hashes to bab32497052d02d788ae4e31886619519a83673b40f4d160e670439319fe4cdd. The processor produces a tensor shaped (1, 17, 3, 512, 512), containing one image represented by 17 views. Job 3 stored the selected vector as FP16. We recovered the teacher text by joining the cached frame to its matching training transition. The prefix prompt included a short list generated from the episode's first frame. The archive omitted that list and the full prompt IDs. The machine record marks the missing text and preserves the prompt template. Job 11 returned a fresh greedy reconstruction. Cache replay The zero correction and independent checkpoint reload each changed the base scores by exactly 0. Reload tolerance was an absolute 0.000001. Run `.venv/bin/python -m checkpoint.decision_audit`. RGB · Decision, hashes and all 17 scores

For a development illustration, seed 3000 at tick 1 had just placed a table and had one wood. The teacher's stage was “craft wood pickaxe” and the immediate action was MAKE_WOOD_PICKAXE. The original CNN ranked that move first at 8.347, then LEFT at 4.471 and RIGHT at 2.498. The returned cache supplies no SmolVLM vector for this frame. The development record preserves the CNN prediction separately. Frame · Development decisions

#### What information reached the vision model?

All 16 historical native PNGs matched byte for byte in RGB after replaying their resets. All 20 development maps had the expected teacher stages on the two clones. The 16-pixel sprite renderer produced a genuine 144 × 144 image of the same state, including the same 7 × 9 world view and two inventory rows. The enlarged image instead repeats pixels from the original 7-pixel sprites.

| Image condition on eight historical pairs | Count correct, zero / three | Both counts | Both stages | Most common wrong prediction |
|---|---|---|---|---|
| Always answer zero | 8/8 · 0/8 | 0/8 | — | 0 on supplied starts |
| Native 63 × 63, binary count prompt | 8/8 · 0/8 | 0/8 | 0/8 | Craft wood pickaxe on 10/16 stage queries |
| Entire frame enlarged to 504 × 504 | 8/8 · 0/8 | 0/8 | 0/8 | Craft wood pickaxe on 16/16 |
| HUD alone, 504 × 112 | 8/8 · 0/8 | 0/8 | — | 0 on every supplied start |
| Full scene plus enlarged HUD | — | — | 0/8 | Craft wood pickaxe on 16/16 |
| Native 16-pixel sprites | 8/8 · 0/8 | 0/8 | 0/8 | Craft wood pickaxe on 16/16 |
| Native plus stated count | — | — | 0/8 | Craft wood pickaxe on 7/8 supplied starts |
| Native plus stated count and recipe prerequisites | — | — | 0/8 | Craft wood pickaxe on 14/16 |

The native stage result reuses job 5 decisions matched by frame hash, goal, question and ordered choices. It got 0/12 complete pairs on seeds 3008–3019 as well. Job 9’s binary count prompt returned zero for every original screen and HUD crop. Adding the simulator count to the stage prompt produced a crafting choice on all 16 frames. Paired results

Job 3's older five-candidate count prompt got 7/8 empty and 0/8 supplied cases correct, including one “2” on an empty start. The fresh binary count query has a different prompt and candidate set. Returned stage predictions · Historical five-candidate scores

On seed 3000 the native and enlarged full frames both produced 17 processor views. The mean absolute difference between their normalized tensor entries was 0.046 for zero wood and 0.048 for three wood. The higher-native-resolution differences were 0.093 and 0.097. HUD alone produced five views. The fixed scene-plus-HUD layout produced 13. These comparisons establish that the inputs changed. All tested stage formats missed both halves of all 12 additional development pairs. The native image won the predeclared tie-break and again missed both halves of eight unused pairs. Development and confirmation Before and after processing · Tensor shapes, differences and hashes

#### Does the previous move explain the stage switch?

The earlier runs saved frame hashes and action histories. We reconstructed the post-placement states, checked the frame hashes, and saved restorable state files. On each of the 20 maps, immediate MAKE_WOOD_PICKAXE earned the native achievement. Keeping the game paused and changing only PLACE_TABLE to NOOP changed the full-screen ridge planner from “craft wood pickaxe” to “collect wood” on **20/20** maps. Executing a real NOOP also gave 0/20 correct post-placement stages, with crafting still immediately possible on all maps. The score swap isolates dependence on the previous-action field. Six scores for each input and map · Real NOOP trajectories

| Frozen decision group | Teacher stage | Original CNN correct immediate move |
|---|---|---:|
| Zero-wood reset | Collect wood | 17/20 |
| Three-wood reset | Place table | 5/20 |
| One wood before placement | Collect wood | 16/20 |
| One wood just after placement | Craft wood pickaxe | 19/20 |
| Same post-placement state after one real NOOP | Craft wood pickaxe | 16/20 |
| Ordinary original-CNN rollout at tick 4 | Collect wood | 19/20 |

All 120 planned decisions qualified. For navigation we accepted an alternative first move if a cloned game followed by the teacher reached the same stage milestone within the teacher's own action count, up to 16 moves. Terminal crafting is an explicit action label. The 20 ordinary rollout frames are a separate sample. Locked seeds and counts · Per-frame labels and CNN scores

#### What the native token test measured

The primary interface uses the original 63 × 63 input on every arm, matching the projection's training distribution. The short list is generated greedily with a 20-token cap. The model receives the current frame and that list. At h0 it has read the prompt, including the list. At h1 and h2 it has also consumed the first and second tokens of one greedy continuation. The control adds zero to the CNN scores. The run records accessible prefix lengths, early stopping, corrections and regressions, timings after warm-up and separate causal replay checks. Map-level resampling estimates the uncertainty of the paired h2 minus h1 accuracy difference within each decision group. Richer text or stage interfaces depend on the result of this fixed-weight comparison.

In the moving game, T generates and consumes one token while the game is paused. A applies the same CNN and latest planner vector to the current frame, then advances the game. When T resumes on a changed frame, the runner rebuilds its image prompt and replays the prefix. The model caches image features on an unchanged frame and recomputes the language sequence each call. The moving test starts a new continuation after an end token. TATA and TTAA each allocate 32 tokens and 32 actions per map. TAA allocates 16 tokens and 32 actions. All use the same eight seeds and matched game randomness. Each event records the current frame hash and the action records the frame on which the planner last thought. Frozen-model runner

Across 120 development decisions, CNN / h0 / h1 / h2 yielded 92 / 89 / 95 / 83 acceptable moves. On 48 fresh decisions they yielded 40 / 42 / 44 / 39. Relative to h1, h2 corrected one and spoiled 13 on development, then corrected zero and spoiled five on confirmation. The added h2 forward pass on a cached frame took a median 36.8 ms on development and 36.9 ms on confirmation. In ordinary rollouts with 32 actions available, TATA and TTAA each crafted on 7/8 maps, and TAA crafted on 6/8. Seed 3012 accounted for the TTAA versus TAA success difference. Group counts, delays, replay joins and per-map outcomes

#### Queue and remaining measurements

| Job | Submitted experiment | Evidence of execution | Returned files |
|---|---|---|---|
| 7 | Pixel PPO throughput and training | Passed | Training ledger and evaluation. At 131,072 training steps the policy crafted on 0/20 ordinary wooden-pickaxe maps and 0/20 stone-transfer maps. |
| 8 | Native CNN plus projection with real SmolVLM tokens | Passed | Replay with per-event frames · Episode traces. From ordinary resets the agent crafted on 3/5 wooden maps and 0/5 stone maps. |
| 9 | Frozen SmolVLM binary inventory probes | Passed | Returned measurements |
| 10 | Reset formats, placement forks and selected-input stage rollouts | Passed | Returned measurements |
| 11 | Fixed-frame h0/h1/h2, moving schedules and image formats | Passed | Returned measurements |
| 12 | Generated versus fixed list with the pixel-derived count | Passed | Returned measurements |
| 13 | Recover replay prefixes and profile serial versus overlapping inference | Passed | Replay predictions · Measured latency |
| 14 | Generation prompt, cap and stopping audit | Passed | Raw continuations and prompt IDs |
| 15 | Fixed-window language adaptation, projection refits, fresh decisions and complete episodes | Passed | Schedule-conditioned report · Ordinary-start replay |
| 16 | Matched short-prefix substitutions, native length extension and independent frozen-head repeat | Passed | Paired causal substitutions and repeat results |

Job 12 compared generated and fixed high-level lists using identical short-instruction generation, pixel readout and CNN weights. Both arms crafted on the same seven of eight ordinary maps and all eight supplied maps. Both probes chose “craft wood pickaxe” on all 32 tested openings, including every one-wood scene before placement. Relative to the recipe, the generated list corrected one first move in each of the four groups and spoiled zero. Generated outputs were a single numeral on 30/32 starts, “0.” on one and “Gone.” on one. Generating the list took a median 0.881 s. The inventory reader returned the correct count on 394/394 learner observations. Per-map subgoals and moves · Exact lists and traces

Job 11 reserves 6400–6407 for format confirmation and 6500–6507 for token confirmation. Job 12 uses development seeds 3008–3015, one thought per action and up to 32 actions per rollout. Each arm receives the current pixel-derived count. A separate stage-choice probe at the opening records what the model selects given its list. The CNN acts on the generated short-token vector. The simulator count is logged for scoring. Job 12 runner · Live coordinator

As a separate nonempty-slot diagnostic, the pixel-template reader distinguished one versus three on 20/20 development pairs using only the two candidate templates. Both frames came from the same reset and both showed a wood icon. This measures template matching with the installed renderer. Frozen SmolVLM's numeral-reading accuracy on nonempty slots remains unmeasured. Distances and predictions

On ordinary wooden-pickaxe teacher episodes for development seeds 3000–3019, the existing ten-template reader received the native 63 × 63 RGB frame at reset and after every action through success. All 20 episodes reached the achievement. Scoring against the simulator inventory gave 69/69 correct at zero wood, 79/79 at one, 72/72 at two and 22/22 at three. These are frame counts from 20 trajectories. The test covers the inventory range encountered on this teacher route with the installed renderer. Reader · Teacher

---

## Record 5 · checkpoint/metrics/partial-plan/TRACE.md

### Model-generated schedule trace

Seed 3000. The teacher initialized the native table-placement decision with 10 actions. All scheduled thought tokens were generated by frozen SmolVLM and all four actions per schedule were selected by the same fitted CNN-plus-projection checkpoint. The player observes a new RGB frame after every executed action. A planning prompt refreshes when a thought follows an action. Consecutive thoughts on the same frame reuse its image features. Times are seconds relative to the end of episode-start list generation.

#### TATATATA

Generated initial list: ' 1. 2. 3. 4. 5. 6. 7' (7.669 s).

| Op | Visible frame | Available generated prefix | Event time, s | Action and consequence |
|---|---:|---|---:|---|
| T | 0 | ' ' | 0.791 | Vector ready at 0.826 |
| A | 0 | ' ' | 0.957 | PLACE_TABLE · place table → craft wood pickaxe |
| T | 1 | ' 1' | 1.741 | Vector ready at 1.775 |
| A | 1 | ' 1' | 1.797 | MAKE_WOOD_PICKAXE · craft wood pickaxe → goal achieved |
| T | 2 | ' 1<end_of_utterance>' | 2.605 | Vector ready at 2.643 |
| A | 2 | ' 1<end_of_utterance>' | 2.664 | LEFT · mine stone → goal achieved |
| T | 3 | ' 1<end_of_utterance><∣im_end∣>' | 3.454 | Vector ready at 3.489 |
| A | 3 | ' 1<end_of_utterance><∣im_end∣>' | 3.510 | DOWN · mine stone → goal achieved |

#### TTAATTAA

Generated initial list: ' 1. 2. 3. 4. 5. 6. 7' (1.406 s).

| Op | Visible frame | Available generated prefix | Event time, s | Action and consequence |
|---|---:|---|---:|---|
| T | 0 | ' ' | 0.779 | Vector ready at 0.813 |
| T | 0 | ' 1' | 0.849 | Vector ready at 0.883 |
| A | 0 | ' 1' | 0.904 | RIGHT · place table → place table |
| A | 1 | ' 1' | 0.927 | RIGHT · place table → place table |
| T | 2 | ' 1.' | 1.854 | Vector ready at 1.896 |
| T | 2 | ' 1. ' | 1.939 | Vector ready at 1.980 |
| A | 2 | ' 1. ' | 2.009 | RIGHT · place table → place table |
| A | 3 | ' 1. ' | 2.040 | RIGHT · place table → place table |

Side-by-side replay · Full event log

---

## Record 6 · checkpoint/metrics/partial-plan/PAIRED.md

### Wooden-pickaxe paired results

Seed 3000 native replay

#### Job 9 paired-smol

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| count | 8 | 0 | 0 | 8 |
| count_crop | 8 | 0 | 0 | 8 |
| stage | 0 | 0 | 0 | 8 |
| stage_given_count | 0 | 0 | 0 | 8 |

#### Job 10 reset

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| screen | 0 | 0 | 0 | 12 |
| crop | 0 | 0 | 0 | 12 |
| reader | 0 | 0 | 0 | 12 |
| given | 0 | 0 | 0 | 12 |
| rule | 0 | 0 | 0 | 12 |

#### Job 10 confirmation

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| reader | 0 | 0 | 0 | 8 |

Job 10 selected the pixel reader on the count tie-breaker. All five formats scored zero complete stage pairs on development. The reader returned both counts correctly on all 12 development and all eight confirmation pairs.

#### Native-image placement forks on seeds 6200–6219

| Controller | Acceptable opening move | Corrected vs preceding controller | Spoiled | Median incremental prefix time |
|---|---:|---:|---:|---:|
| CNN | 9/20 | — | — | — |
| h0 | 7/20 | 1 | 3 | 897.4 ms |
| h1 | 16/20 | 9 | 0 | 35.6 ms |
| h2 | 7/20 | 0 | 9 | 34.5 ms |

All 20 openings were reconstructed and verified against their returned frame hashes and previous actions. Equivalent navigation moves were scored with the predeclared milestone test. The second token spoiled nine openings and corrected zero. Per-map actions

#### One wood with the job 10 stage-conditioned expert

| Scene | Correct stage | Acceptable first move | Both | Maps |
|---|---:|---:|---:|---:|
| before | 0 | 12 | 0 | 20 |
| post | 7 | 18 | 7 | 20 |

Job 10 fed the selected stage ID to the gated expert. Job 12 uses the original CNN and token projection.

#### Job 11 development stage choices

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| native | 0 | 0 | 0 | 12 |
| enlarged | 0 | 0 | 0 | 12 |
| full_with_hud | 0 | 0 | 0 | 12 |
| native16 | 0 | 0 | 0 | 12 |
| given | 0 | 0 | 0 | 12 |
| rule | 0 | 0 | 0 | 12 |

#### Job 11 confirmation stage choices

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| native | 0 | 0 | 0 | 8 |

#### Native token decisions on dev maps

| Group | CNN | h0 | h1 | h2 | h2 corrected | h2 spoiled | Median added h2 time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 16/20 | 16/20 | 16/20 | 16/20 | 0 | 0 | 37.6 |
| ordinary-cnn-tick4 | 19/20 | 19/20 | 18/20 | 18/20 | 0 | 0 | 36.4 |
| post | 19/20 | 18/20 | 18/20 | 15/20 | 0 | 3 | 36.3 |
| post-noop | 16/20 | 14/20 | 15/20 | 14/20 | 0 | 1 | 36.8 |
| reset0 | 17/20 | 17/20 | 17/20 | 17/20 | 1 | 1 | 37.0 |
| reset3 | 5/20 | 5/20 | 11/20 | 3/20 | 0 | 8 | 36.6 |

| Group | CNN → h0 corrected / spoiled | h0 → h1 corrected / spoiled | h1 → h2 corrected / spoiled |
|---|---:|---:|---:|
| before | 1 / 1 | 0 / 0 | 0 / 0 |
| ordinary-cnn-tick4 | 0 / 0 | 0 / 1 | 0 / 0 |
| post | 0 / 1 | 0 / 0 | 0 / 3 |
| post-noop | 0 / 2 | 1 / 0 | 0 / 1 |
| reset0 | 0 / 0 | 0 / 0 | 1 / 1 |
| reset3 | 1 / 1 | 6 / 0 | 0 / 8 |

2 replay actions match on RGB hash and previous action. Fixed-frame probes regenerate the list on that frame.

- ordinary reset, frame 0, CNN/h0/h1/h2 LEFT / LEFT / LEFT / LEFT
- ordinary reset, frame 4, CNN/h0/h1/h2 LEFT / LEFT / LEFT / LEFT

#### Native token decisions on confirmation maps

| Group | CNN | h0 | h1 | h2 | h2 corrected | h2 spoiled | Median added h2 time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 6/8 | 8/8 | 8/8 | 8/8 | 0 | 0 | 36.8 |
| ordinary-cnn-tick4 | 8/8 | 8/8 | 8/8 | 8/8 | 0 | 0 | 37.2 |
| post | 7/8 | 7/8 | 7/8 | 7/8 | 0 | 0 | 36.3 |
| post-noop | 7/8 | 7/8 | 7/8 | 5/8 | 0 | 2 | 36.4 |
| reset0 | 7/8 | 8/8 | 8/8 | 8/8 | 0 | 0 | 51.4 |
| reset3 | 5/8 | 4/8 | 6/8 | 3/8 | 0 | 3 | 37.3 |

| Group | CNN → h0 corrected / spoiled | h0 → h1 corrected / spoiled | h1 → h2 corrected / spoiled |
|---|---:|---:|---:|
| before | 2 / 0 | 0 / 0 | 0 / 0 |
| ordinary-cnn-tick4 | 0 / 0 | 0 / 0 | 0 / 0 |
| post | 0 / 0 | 0 / 0 | 0 / 0 |
| post-noop | 0 / 0 | 0 / 0 | 0 / 2 |
| reset0 | 1 / 0 | 0 / 0 | 0 / 0 |
| reset3 | 0 / 1 | 2 / 0 | 0 / 3 |

0 replay actions match on RGB hash and previous action. Fixed-frame probes regenerate the list on that frame.


#### Native moving-game outcomes

| Seed | TATA | TTAA | TAA |
|---|---:|---:|---:|
| 3008 | 9 | 9 | 9 |
| 3009 | Miss | Miss | Miss |
| 3010 | 9 | 9 | 9 |
| 3011 | 8 | 8 | 8 |
| 3012 | 12 | 16 | Miss |
| 3013 | 12 | 12 | 18 |
| 3014 | 9 | 9 | 9 |
| 3015 | 14 | 14 | 14 |

Values give the action that earned the pickaxe within the 32-action budget.
Waiting for a second token gained 1 and lost 0 successes on 8 paired maps.

#### Pixel-readout plan comparison

| Start | Maps | Fixed correct move | Generated correct move | Corrected | Spoiled | Both stages correct across each reset/fork pair* | Fixed / generated successes |
|---|---:|---:|---:|---:|---:|---|---|
| ordinary | 8 | 7 | 8 | 1 | 0 | 0 / 0 | 7 / 7 |
| supplied | 8 | 2 | 3 | 1 | 0 | — | 8 / 8 |
| before | 8 | 7 | 8 | 1 | 0 | 0 / 0 | 0 / 0 |
| post | 8 | 5 | 6 | 1 | 0 | — | 5 / 6 |

*Stage-pair entries give fixed then generated counts. Fork outcomes cover one action. Ordinary and supplied outcomes cover up to 32 actions.

##### One-wood decisions

| Map | Scene | Target stage | Fixed stage / move | Generated stage / move |
|---|---|---|---|---|
| 3008 | before | collect wood | craft wood pickaxe / DOWN | craft wood pickaxe / DOWN |
| 3008 | post | craft wood pickaxe | craft wood pickaxe / MAKE_WOOD_PICKAXE | craft wood pickaxe / MAKE_WOOD_PICKAXE |
| 3009 | before | collect wood | craft wood pickaxe / LEFT | craft wood pickaxe / RIGHT |
| 3009 | post | craft wood pickaxe | craft wood pickaxe / MAKE_WOOD_PICKAXE | craft wood pickaxe / MAKE_WOOD_PICKAXE |
| 3010 | before | collect wood | craft wood pickaxe / RIGHT | craft wood pickaxe / RIGHT |
| 3010 | post | craft wood pickaxe | craft wood pickaxe / MAKE_WOOD_PICKAXE | craft wood pickaxe / MAKE_WOOD_PICKAXE |
| 3011 | before | collect wood | craft wood pickaxe / DO | craft wood pickaxe / DO |
| 3011 | post | craft wood pickaxe | craft wood pickaxe / DOWN | craft wood pickaxe / DOWN |
| 3012 | before | collect wood | craft wood pickaxe / LEFT | craft wood pickaxe / LEFT |
| 3012 | post | craft wood pickaxe | craft wood pickaxe / LEFT | craft wood pickaxe / MAKE_WOOD_PICKAXE |
| 3013 | before | collect wood | craft wood pickaxe / LEFT | craft wood pickaxe / LEFT |
| 3013 | post | craft wood pickaxe | craft wood pickaxe / MAKE_WOOD_PICKAXE | craft wood pickaxe / MAKE_WOOD_PICKAXE |
| 3014 | before | collect wood | craft wood pickaxe / DO | craft wood pickaxe / DO |
| 3014 | post | craft wood pickaxe | craft wood pickaxe / LEFT | craft wood pickaxe / UP |
| 3015 | before | collect wood | craft wood pickaxe / LEFT | craft wood pickaxe / LEFT |
| 3015 | post | craft wood pickaxe | craft wood pickaxe / MAKE_WOOD_PICKAXE | craft wood pickaxe / MAKE_WOOD_PICKAXE |

Actual lists, token IDs, observations and episode outcomes

Pixel counts matched on 394/394 observations, including terminal frames. Median generated-list time was 0.881 s. The fixed list required zero model calls.

#### Inference timing on the pixel-readout controller

| Frame | Timing pairs | Serial median | Overlap median | Median paired saving |
|---|---:|---:|---:|---:|
| reset0 | 10 | 903.2 ms | 885.9 ms | 18.7 ms |
| reset3 | 10 | 911.7 ms | 902.1 ms | 20.7 ms |

Ten warmed pairs per seed-3008 frame used alternating run order. Each call encoded the frame anew. The CPU CNN and T4 short-token branch ran concurrently, then combined scores before dispatch. The runner checked the token, action and logits against the reference on every run. Timings exclude reset-list generation and game stepping. Timing records

---

## Record 7 · checkpoint/metrics/partial-plan/REPLAY.md

### Wooden-pickaxe replay on seed 3000

Job 8 ran frozen SmolVLM-256M-Instruct at revision `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` with the original pixel CNN and its saved additive hidden-state projection. Ten teacher actions brought the ordinary map to its first table-placement decision. The scheduled agent then took four actions on each branch. Both branches received the native 63 × 63 image.

Both branches generated the exact initial list `" 1. 2. 3. 4. 5. 6. 7"`. The quotes preserve the leading space. List generation took 7.669 s for TATA and 1.406 s for TTAA in run order.

| Seed 3000 opening | CNN alone | After one token | After two tokens | Crafted within four actions |
|---|---|---|---|---|
| Alternate thought and action | PLACE_TABLE | PLACE_TABLE | — | Yes, action 2 |
| Think twice then act twice | PLACE_TABLE | — | RIGHT | No |

The second thought appended token 33 to token 216 on the unchanged frame. Its vector was ready 70 ms after the first vector. The next action used that prefix, and the following action reused it on frame 1. Planning resumed on frame 2 with both tokens in the prompt. Each thought re-encoded a changed frame and carried the prefix forward. The trace includes tokens emitted after an end marker. The returned trace stores prefix IDs, actions and frame hashes. The model’s hidden vectors and 17 action logits were not saved for these events.

Side-by-side animation · Returned event log

#### TATATATA

| Event | Current frame | New token ID | Prefix consumed by controller or planner | CNN alone | Executed move | Resulting frame |
|---|---|---:|---|---|---|---|
| T | 0 | 216 | " " | — | — | — |
| A | 0 | — | " " | PLACE_TABLE | PLACE_TABLE | 1 |
| T | 1 | 33 | " 1" | — | — | — |
| A | 1 | — | " 1" | MAKE_WOOD_PICKAXE | MAKE_WOOD_PICKAXE | 2 |
| T | 2 | 49279 | " 1<end_of_utterance>" | — | — | — |
| A | 2 | — | " 1<end_of_utterance>" | LEFT | LEFT | 3 |
| T | 3 | 2 | " 1<end_of_utterance><&#124;im_end&#124;>" | — | — | — |
| A | 3 | — | " 1<end_of_utterance><&#124;im_end&#124;>" | LEFT | DOWN | 4 |

#### TTAATTAA

| Event | Current frame | New token ID | Prefix consumed by controller or planner | CNN alone | Executed move | Resulting frame |
|---|---|---:|---|---|---|---|
| T | 0 | 216 | " " | — | — | — |
| T | 0 | 33 | " 1" | — | — | — |
| A | 0 | — | " 1" | PLACE_TABLE | RIGHT | 1 |
| A | 1 | — | " 1" | RIGHT | RIGHT | 2 |
| T | 2 | 30 | " 1." | — | — | — |
| T | 2 | 216 | " 1. " | — | — | — |
| A | 2 | — | " 1. " | RIGHT | RIGHT | 3 |
| A | 3 | — | " 1. " | UP | RIGHT | 4 |

#### From the ordinary reset

The same map also has a full episode starting at zero wood. The alternating agent missed the pickaxe within 32 actions. The replay shows the current and resulting frame at every event. Each input frame was reconstructed from the recorded seed and action history and verified against the returned RGB hash. Ordinary seed 3000 replay · Episode records

Across the five ordinary wooden-pickaxe episodes, the projected controller succeeded on seeds 3001, 3002 and 3004 and missed on 3000 and 3003. The original CNN alone had the same five outcomes. The placement replay establishes that token timing can change a move. These full episodes give no gain in pickaxe success on the five matched maps. CNN episode records

On the ordinary episode, job 11 matched both frame 0 and frame 4 by RGB hash and previous move. The CNN alone, h0, h1 and h2 all chose LEFT on both frames. The job 11 fixed-frame protocol regenerated the list on the current frame. Its predeclared cases did not include the teacher-initialized placement opening. All six groups and the moving-game comparison

#### Recovered prefix predictions on the placement replay

Job 13 replayed every logged thought and matched every executed move. For each action frame it also held the original high-level list fixed and generated a new short instruction from the empty prefix. The h0, h1 and h2 columns show those same-frame predictions. The executed column includes the prefix history and thought schedule from job 8.

| Schedule | Frame | CNN | h0 | h1 | h2 | Executed |
|---|---:|---|---|---|---|---|
| TATATATA | 0 | PLACE_TABLE | PLACE_TABLE | PLACE_TABLE | RIGHT | PLACE_TABLE |
| TATATATA | 1 | MAKE_WOOD_PICKAXE | MAKE_WOOD_PICKAXE | MAKE_WOOD_PICKAXE | MAKE_WOOD_PICKAXE | MAKE_WOOD_PICKAXE |
| TATATATA | 2 | LEFT | RIGHT | RIGHT | RIGHT | LEFT |
| TATATATA | 3 | LEFT | LEFT | LEFT | LEFT | DOWN |
| TTAATTAA | 0 | PLACE_TABLE | PLACE_TABLE | PLACE_TABLE | RIGHT | RIGHT |
| TTAATTAA | 1 | RIGHT | RIGHT | RIGHT | RIGHT | RIGHT |
| TTAATTAA | 2 | RIGHT | RIGHT | RIGHT | RIGHT | RIGHT |
| TTAATTAA | 3 | UP | RIGHT | RIGHT | RIGHT | RIGHT |

All 17 scores for each evaluated condition

---

## Record 8 · checkpoint/metrics/schedule-adaptation/REPORT.md

### Craftax schedule-conditioned planner experiment

adapted37 generated both the exact remaining list and the short instruction on 34/48 fresh decisions. Correctness at h0 and h2 agreed on 48/48 comparable frames.
adapted91 generated both the exact remaining list and the short instruction on 34/48 fresh decisions. Correctness at h0 and h2 agreed on 48/48 comparable frames.

The primary generated-list and fixed-recipe agents executed identical action sequences on 8/8 full episodes. Ordinary-start replay

The primary window has ten events, `TTTATTTATA`. Its three dispatches follow three, three and one thought slots. Each thought segment starts from the latest 63 × 63 frame, pixel-derived wood count, reset plan, and previous executed action. An end token closes the segment early. A second consecutive action reuses the latest vector while the CNN reads the updated frame.

#### Generation check

On native seed 3008, the original list prompt filled the 20-token cap with a numbered skeleton on both reset frames. Adding the count made generation stop at an end-of-utterance token on all five tested scenes. Raising the count-conditioned cap to 64 reproduced all five outputs exactly. The concrete prompt and literal copying control also failed to produce the recipe. Prompt tokens include a single chat start, the image block, the user-turn terminator and the assistant suffix. Raw prompts, outputs and stop IDs · Generation settings

#### Training

378 action segments from training seeds 2000–2015 include ordinary demonstrations, supplied wood, one wood before and after placement, and a real post-placement NOOP. Each example includes its current RGB and previous executed action. The short targets are “collect wood”, “place table” and “craft tool”. The list target contains the remaining recipe steps. Grounding uses stage instructions without directional labels. The first verb of each short target fits in one token. Demonstration segments · Training and evaluation code · CNN-only trajectories

Two independently initialized rank-8 LoRA adapters updated query and value projections in the last 12 language layers. The visual encoder, connector, rest of the backbone and original CNN remained frozen. Each fit used 480 balanced supervised updates. Short-text loss weights both the complete instruction and its dispatch prefix. Each arm received its own action projection, refitted from zero using CNN logits and both teacher and model-generated causal prefixes. Projection fitting gives extra weight to the state available at the scheduled action. The historical native-image projection and job 12 results are preserved.

The worker recorded 0.537 T4 process-hours including setup, feature extraction, fitting and evaluation. Worker ledger

#### Fresh decisions

| Backbone and projection | CNN | h0 | h1 | h2 | h1 vs CNN corrected / spoiled | h2 vs h1 corrected / spoiled |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 39/48 | 45/48 | 45/48 | 44/48 | 8 / 2 | 0 / 1 |
| adapted37 | 39/48 | 45/48 | 44/48 | 45/48 | 7 / 2 | 1 / 0 |
| adapted91 | 39/48 | 44/48 | 43/48 | 44/48 | 7 / 3 | 1 / 0 |

Each entry uses the available prefix as denominator. EOS counts as a consumed token and later ungenerated prefixes are unavailable. The six decision groups contain eight maps each. Equivalent navigation moves use the same milestone criterion as the frozen checkpoint.

| Group | CNN | Frozen h1 / h2 | Adapted 37 h0 | Adapted 37 h1 | Adapted 37 h2 | h2 corrected / spoiled | Adapted 91 h1 / h2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 6/8 | 6/8 · 6/8 | 7/8 | 7/8 | 7/8 | 0 / 0 | 7/8 · 7/8 |
| ordinary-cnn-tick4 | 7/8 | 8/8 · 7/8 | 8/8 | 7/8 | 8/8 | 1 / 0 | 6/8 · 7/8 |
| post | 8/8 | 8/8 · 8/8 | 8/8 | 8/8 | 8/8 | 0 / 0 | 8/8 · 8/8 |
| post-noop | 7/8 | 8/8 · 8/8 | 8/8 | 8/8 | 8/8 | 0 / 0 | 8/8 · 8/8 |
| reset0 | 7/8 | 7/8 · 7/8 | 7/8 | 7/8 | 7/8 | 0 / 0 | 7/8 · 7/8 |
| reset3 | 4/8 | 8/8 · 8/8 | 7/8 | 7/8 | 7/8 | 0 / 0 | 7/8 · 7/8 |

| Arm | Available h1 / h2 pairs | Median incremental h2 (ms) |
|---|---:|---:|
| frozen | 48 | 34.0 |
| adapted37 | 48 | 38.4 |
| adapted91 | 48 | 38.1 |

The incremental measurement reuses the current visual encoding and includes the language forward, greedy choice and hidden-state transfer.


#### Generated language

| Arm | Exact remaining list | Exact short instruction | Correct first verb | Both zero / three stages | Both one-wood stages | Both one-wood stages with fixed recipe | Both before / post-NOOP with fixed recipe |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 0/48 | 0/48 | 0/48 | 0/8 | 0/8 | 0/8 | 0/8 |
| adapted37 | 34/48 | 34/48 | 34/48 | 8/8 | 1/8 | 8/8 | 0/8 |
| adapted91 | 34/48 | 34/48 | 34/48 | 8/8 | 1/8 | 8/8 | 0/8 |

Full-text matching trims surrounding whitespace and requires the target wording. For the fixed-recipe before / post-NOOP pair, both frames have one wood, the same previous NOOP and the same high-level text. The scene supplies the distinguishing input.

#### Complete wooden-pickaxe episodes

| Arm | Schedule | Reset list | Ordinary crafted | Supplied crafted | Median startup incl. first vision pass (s) | Later dispatch median / p95 / longest (ms) |
|---|---|---|---:|---:|---:|---:|
| CNN alone | A | — | 3/4 | 4/4 | — | — |
| frozen | TAA | generated | 3/4 | 4/4 | 1.910 | 30.9 / 1084.2 / 1117.7 |
| frozen | TATA | generated | 3/4 | 4/4 | 1.904 | 893.1 / 1129.2 / 1148.5 |
| frozen | TTAA | generated | 3/4 | 4/4 | 1.955 | 31.9 / 1160.1 / 1182.4 |
| frozen | TTTATTTATA | generated | 3/4 | 4/4 | 1.954 | 953.4 / 1224.1 / 12317.8 |
| adapted37 | TAA | generated | 3/4 | 4/4 | 1.265 | 31.9 / 1102.4 / 1148.7 |
| adapted37 | TATA | generated | 3/4 | 4/4 | 1.298 | 899.2 / 1129.0 / 1154.7 |
| adapted37 | TTAA | generated | 3/4 | 4/4 | 1.303 | 31.9 / 1152.1 / 1214.4 |
| adapted37 | TTTATTTATA | fixed | 3/4 | 4/4 | 0.547 | 970.2 / 1247.5 / 1287.2 |
| adapted37 | TTTATTTATA | generated | 3/4 | 4/4 | 1.287 | 970.5 / 1239.5 / 1284.0 |
| adapted91 | TTTATTTATA | generated | 3/4 | 4/4 | 1.239 | 970.0 / 1219.8 / 12114.7 |

Each schedule has the same 32-action cap on seeds 7200–7203. Later dispatch intervals include the preceding game step, observation and inference. Per-action timings and the first dispatch from reset are in the episode records. Primary adapted replay from the first ordinary reset

#### Instructions at actual dispatch

Fixed-frame decisions regenerate the high-level list at each probe. Full episodes keep the list written at reset. Each serial episode was reconstructed from its initial seed and executed moves; every before/after RGB hash was verified before scoring the first word of the available prefix against the teacher’s current stage.

| Arm | Schedule | Reset list | Correct verb at dispatch | Collect / place / craft dispatches |
|---|---|---|---:|---:|
| adapted37 | TAA | generated | 77/84 | 70 / 7 / 7 |
| adapted37 | TATA | generated | 84/84 | 70 / 7 / 7 |
| adapted37 | TTAA | generated | 77/84 | 70 / 7 / 7 |
| adapted37 | TTTATTTATA | fixed | 84/84 | 70 / 7 / 7 |
| adapted37 | TTTATTTATA | generated | 84/84 | 70 / 7 / 7 |
| adapted91 | TTTATTTATA | generated | 84/84 | 70 / 7 / 7 |
| frozen | TAA | generated | 0/91 | 70 / 7 / 8 |
| frozen | TATA | generated | 0/84 | 70 / 7 / 7 |
| frozen | TTAA | generated | 0/87 | 73 / 7 / 7 |
| frozen | TTTATTTATA | generated | 0/84 | 70 / 7 / 7 |

In both TAA and TTAA the primary adapted agent carried a placement instruction into all seven crafting moves. The CNN read the current image and crafted anyway. The ten-event schedule and TATA refreshed the thought for every move. Six additional frozen-TAA decisions on seed 7203 required returning to the table, a stage outside the three trained phrases. Per-dispatch scoring and executed actions

#### Complete-episode CPU and T4 overlap

| Seed | Start wood | Actions | Serial elapsed (s) | Overlap elapsed (s) | Serial / overlap longest later wait (ms) |
|---:|---:|---:|---:|---:|---:|
| 7200 | 0 | 10 | 10.664 | 21.548 | 1281.1 / 11906.9 |
| 7200 | 3 | 2 | 2.384 | 2.317 | 980.7 / 966.9 |
| 7201 | 0 | 24 | 24.362 | 24.032 | 1284.0 / 1229.9 |
| 7201 | 3 | 2 | 2.357 | 2.355 | 962.1 / 980.9 |
| 7202 | 0 | 32 | 32.343 | 32.035 | 1246.0 / 1216.3 |
| 7202 | 3 | 2 | 2.634 | 2.358 | 1179.2 / 955.4 |
| 7203 | 0 | 10 | 10.244 | 9.819 | 1199.2 / 962.9 |
| 7203 | 3 | 2 | 2.741 | 2.301 | 949.2 / 957.6 |

| Pixel wood count at action | Paired dispatches | Serial median (ms) | Overlap median (ms) | Median paired saving (ms) |
|---:|---:|---:|---:|---:|
| 0 | 42 | 970.7 | 957.3 | 10.3 |
| 1 | 25 | 961.8 | 960.8 | 6.6 |
| 2 | 10 | 995.9 | 958.5 | 26.6 |
| 3 | 7 | 278.0 | 185.6 | 11.0 |

Median paired whole-episode time saved was 0.292 s across eight matched starts. The two modes alternated run order. The pixel inventory reader matched 934/934 action-frame records, including repeated arms. The simulator label was used only for scoring.

The eight primary episodes totaled 87.73 s serial and 96.76 s overlapped. The longest later action interval was 1.284 s serial and 11.907 s overlapped. The first ordinary overlap episode had a long second dispatch interval. The trace does not isolate the source of that delay.

#### Artifacts

- **frozen** Decisions · Episodes and per-action timings · Action projection
- **adapted37** Decisions · Episodes and per-action timings · Action projection · Language adapter
- **adapted91** Decisions · Episodes and per-action timings · Action projection · Language adapter

#### Independent matched repeat

| Training seed | Frozen h0 / h1 / h2 | Adapted h0 / h1 / h2 | h1 moves gained / lost after adaptation | h2 moves gained / lost |
|---:|---|---|---:|---:|
| 37 | 45/48 · 45/48 · 44/48 | 45/48 · 44/48 · 45/48 | 1 / 2 | 2 / 1 |
| 91 | 45/48 · 44/48 · 44/48 | 44/48 · 43/48 · 44/48 | 1 / 2 | 1 / 1 |

The repeat frozen projection crafted on 3/4 ordinary starts and 4/4 supplied starts under the primary schedule.

#### Instruction substitution on fixed frames

The primary adapted checkpoint was reloaded and reproduced all generated short IDs and moves on the 48 decisions. Each frame then received all three two-token instructions with the original plan and previous action. The simulator label identified the teacher-matched instruction for scoring. The other two interventions each contribute one outcome per frame.

| Forced instruction | Frames × instructions | Correct at first token | Correct at second token |
|---|---:|---:|---:|
| Teacher-matched | 48 | 45/48 | 44/48 |
| Other two | 96 | 78/96 | 88/96 |

At token 1, substituting the teacher-matched prefix for each alternative corrected 14 and spoiled 2 of 96 paired comparisons (two per frame).

At token 2, substituting the teacher-matched prefix for each alternative corrected 3 and spoiled 3 of 96 paired comparisons (two per frame).

Changing the forced text changed the predicted move on 13/48 frames after one token and 8/48 after two. This tests sensitivity to the specific instruction tokens with model parameters and scene held fixed. Per-frame interventions

Across the 16 reset confirmation frames, median initial vision preparation took 0.767 s and median list decoding after vision preparation took 0.477 s. All decoded IDs matched the original adapted run. Startup timings

The frozen native prompt was also rerun at 64 tokens. On reset0 it returned ' 1. 2. 3. 4. 5. 6. 7. 8. 9. 10.<end_of_utterance>' and on reset3 it returned ' 1. 2. 3. 4. 5. 6. 7. 8. 9. 10.<end_of_utterance>'. Untrimmed continuations

Repeat frozen decisions · Repeat frozen episodes · Repeat projection

---

## Record 9 · checkpoint/night/protocol.md

### Frozen evaluation protocol

All 530 attempted states and eligibility flags were fixed before scoring. No exclusions. S0 comprises 50 locked ordinary maps, S1–S4 each 20. Use all locked maps for CPU controls. The 390 CPU development episodes establish throughput for this part. Run S4 after the wooden cases. Official final maps 4000–4039 stay reserved.

For the T4 use job 17's 18 representative episodes to forecast the language workload. Use the mean paired runtime for each family with a 25% overhead allowance, and account separately for the development queue. Primary schedule TTTATTTATA was fixed in training. In order of priority, run adapted37 and adapted91 M and B4 on the same S0/S1/S2 maps, then S3. If the 12-hour envelope cannot accommodate all families, drop S3 first, then take a common leading fraction of core base maps for both adapters. Reserve one hour for revision. No locked outcomes enter this calculation. All trials stop on native termination, achievement, or action cap. Wood horizons 32/64/128 are cuts of one trajectory. Stone cap is 256.

Compare paired completion differences using base-map bootstrap, clustering variants and sampling repeats within each map. Public primary sample is 30. Samples 31 and 32 measure sensitivity on the first three base maps only. Analyze adapters separately. For S1 compare three versus zero, and one-table versus one-empty. For S2 compare barrier versus clear. For S3 compare dead-end versus open.

Replay ordinary on the first locked S0 seed. For recovery choose the lowest locked S3 dead-end seed with entry into the direct corridor, visible dead end, retreat to its mouth and subsequent wood acquisition, preferring M37, B4 then GRU in that order within a seed. If absent, show the first observed attempted recovery or first dead-end failure. Representative failure is the first unsuccessful locked S2 barrier episode on ascending seed with the same method priority. Inspect h0/zero counterfactuals on the first three actions of the lowest locked seed per variant. These are single-action comparisons.

S1 training included inventory and table interventions. S2/S3 use familiar native water collision; layouts are constructed and teacher-verified. The no-spawn edits and mirrored or rotated geometry limit interpretation. Planner observations contain only current RGB, its count readout, goal, plan and previous action. The teacher and true inventory are recorded by the evaluator. The symbolic survival policy has its own native inputs and objective.

The 18-episode pilot returned 877 actions in 429.20 episode-seconds and 0.149 T4 worker-hours inclusive of setup. The initial workload estimate of 9.83 hours includes development, both adapters, one revision hour and overhead for eight family jobs. All declared locked maps fit. Splitting those eight jobs into 24 smaller jobs adds an estimated 0.47 hour at the pilot's measured startup rate, for approximately 10.30 T4-hours. Ordering is adapted37 followed by adapted91. Cache hit rates depend on previously processed frames; latency claims use the separate uncached profile.

After all frozen B4/M trajectories return, choose between two development failure targets by the larger M37 failure count over the ten matched barrier or one-table starts (tie goes to barrier). Continue the adapted37 language weights for 240 updates with retained demonstration replay, and refit the 17-action projection on both generated and teacher prefixes. For the detour, supervise two-word movement instructions only where the tree is inside the visible crop. Confirm on the first eight reserved base maps of the selected family with original and revised B4/M and all matched CPU controls. Do not use locked or revision scenes in gradient updates. This measures transfer to additional maps from that constructed family.

Job 18 failed during the coordinator's archive download and published no episodes or worker ledger. Jobs listed in development-retries.jsonl rerun its declared cases with the same inputs. The retry splits maps into groups of at most four and runs each schedule-control family separately. The timing retry measures explicit CUDA synchronization as a subset of the enclosing component time. Completion denominators exclude job 18. Its exact GPU time is unknown; the enclosing queue interval was approximately one hour. The recovery introduces extra worker startups.

---

## Record 10 · checkpoint/night/public-blocker.md

### Released Craftax Classic PPO-RNN

The pinned release tree contains the 1B-frame Classic symbolic checkpoint. Its YAML specifies 512 hidden units, 4,096 environments, 128 rollout steps, eight minibatches, four update epochs and training seed 1052302743. The evaluation adapter uses recurrent memory, 17 native actions, and categorical sampling at temperature 1. Both research repositories and the compatible submodule are pinned in the model manifest.

The CPU VM retrieved release metadata and imported the original loader in an isolated environment. Checkpoint restoration still requires two binary files beneath `1000000000/default/ocdbt.process_0/d/`.

| Filename | Bytes | SHA-256 |
|---|---:|---|
| 369457b7c6608f1adf28eb88024d6b91 | 31,166,464 | 25bead7246dcfff317ab909012529b50f77ce42d2b976cd3d66baf4e3013ef6d |
| 6bb110a840637eede93e25f5356236f9 | 5,246,976 | f2e86dd7454e40b6286af72bd0c2c1a1df1914c39f1fef20c0a37f32accff16b |

The download redirects to us.aws.cdn.hf.co, which the VM could not access. The escalated download could not start because the sandbox could not enforce its deny-read rule across /var/run. Approval to use the alternate Colab transfer was requested. There is no native score or matched tool trajectory until a real restore executes. The downloader validates already-present files and resumes missing ones.

Original project · Pinned release · Release metadata and content hashes · Commands

---

## Record 11 · checkpoint/night/REPORT.md

### Craftax Classic on unused maps

Returned primary and repeated-sampling trajectories: {'dev': 408, 'locked': 980}. Counts below use one sampling key per map. Each denominator is the number of returned eligible starts for that cell.

**Compute status.** The queue drained after 35 T4 allocation failures. The final two requests, jobs 58 and 59, were cancelled before dispatch. The coordinator reported a nonzero exit from Colab session creation. Job 18 separately failed while returning its archive. The unmatched frozen cases, uncached profile and reserved-map revision remain incomplete. Device ledger · Resume commands

#### Ordinary wooden pickaxe

| Policy | Inputs and training | 32 actions | 64 actions | 128 actions | Mean episode s |
|---|---|---|---|---|---|
| B1 | RGB, goal, previous action · 714 updates | 38/50 | 39/50 | 40/50 | 0.20 |
| B2 | same + recurrent memory · 740 cumulative updates | 29/50 | 31/50 | 38/50 | 0.25 |
| B3 | B1 + pixel wood count · 256 head updates | 42/50 | 43/50 | 44/50 | 0.11 |
| B2-count | B2 + count · 256 head updates | 30/50 | 32/50 | 37/50 | 0.25 |
| PPO | local symbolic state, survival reward · 1B environment frames | pending | pending | pending | — |
| B4 (37) | RGB + count + generated plan · LoRA 480 updates, h0 | 33/40 | 33/40 | 35/40 | 24.04 |
| M (37) | same + generated thought · LoRA 480 updates, 3/3/1 tokens | 33/40 | 33/40 | 33/40 | 15.25 |
| B4 (91) | RGB + count + generated plan · LoRA 480 updates, h0 | pending | pending | pending | — |
| M (91) | same + generated thought · LoRA 480 updates, 3/3/1 tokens | pending | pending | pending | — |

Giving the original CNN the wood readout raised ordinary completion from 40/50 to 44/50. The paired 95% map-bootstrap interval for the eight-percentage-point gain is +2 to +16 points. The corresponding GRU change was −2 points (−14 to +10). The stronger effect was on the clear S2 route, where B3 reached 19/20 and B1 reached 0/20. Both scored 0/20 at the barrier. Inventory-control comparisons

Elapsed times include evaluator work and startup. The T4 rollout cache can favor the second policy on the same map. Use the uncached serial/overlap subset for deployment timing. The game advances on each executed action.

#### Controlled wooden tasks

| Policy | Zero | Three | One, empty | One, table | Clear | Barrier | Open | Dead end |
|---|---|---|---|---|---|---|---|---|
| B1 | 14/20 | 19/20 | 16/20 | 16/20 | 0/20 | 0/20 | 5/20 | 0/20 |
| B2 | 12/20 | 18/20 | 14/20 | 8/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| B3 | 13/20 | 20/20 | 16/20 | 16/20 | 19/20 | 0/20 | 5/20 | 0/20 |
| B2-count | 11/20 | 15/20 | 11/20 | 10/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| PPO | pending | pending | pending | pending | pending | pending | pending | pending |
| B4 (37) | pending | pending | pending | pending | pending | pending | pending | pending |
| M (37) | pending | pending | pending | pending | pending | pending | pending | pending |
| B4 (91) | pending | pending | pending | pending | pending | pending | pending | pending |
| M (91) | pending | pending | pending | pending | pending | pending | pending | pending |

All 530 attempted starts were retained. Each custom pair shares a native map, nuisance state, previous NOOP and transition random stream. S1 edits a 5×5 grass patch with three trees. S2 begins with two wood and an enclosed visible tree. Its L-shaped water barrier increases the teacher route from five to eight actions. S3 has a second passage and a mirrored or rotated layout. The teacher takes eight actions on the open route and twelve around the dead end. Entry, visibility of the obstructing tile, retreat, subsequent collection and final crafting are recorded separately. CPU policies B1 and B3 have one previous action of history. B2 carries GRU state. The language arms refresh the current image and carry the initial plan and previous move.

On the 20 locked S3 dead ends, the GRU saw the obstructing location on 14 maps, entered the direct corridor on nine and returned to the mouth after exposure on four. It acquired wood after retreat on zero. The original CNN saw the obstruction and entered the corridor on 15 maps and returned on zero. This identifies where recovery broke down; the remaining starts provide no evidence that the agent ignored a visible dead end.

The S1 inventory and table combinations appeared in adaptation on earlier maps, including previous NOOP after placement. S2/S3 use familiar Craftax movement and collision in constructed layouts. New maps and longer teacher routes support a layout-transfer test. They do not establish a new mechanic.

#### Stone progress

| Policy | Wood tool | Stone mined | Craft-ready | Stone tool by 256 |
|---|---|---|---|---|
| B1 | 17/20 | 12/20 | 6/20 | 4/20 |
| B2 | 10/20 | 5/20 | 4/20 | 4/20 |
| stone-CNN | 15/20 | 10/20 | 3/20 | 2/20 |

B1 and B2 were trained with wooden and stone goals. The separate late-wood-defer CNN adds 128 updates on stone demonstrations. The language adaptation was trained for wood.

Native milestones

#### What the planner changes

On exactly the same ordinary maps: B1 32/40, B2 33/40, B3 36/40, B4 (37) 35/40, M (37) 33/40. Relative to h0, thought generation gained 0 completions and lost 2.

Paired map comparisons

| Family | Comparison | Base maps | Difference (percentage points) | 95% map-bootstrap interval |
|---|---|---|---|---|
| S0 | M37 minus B437 | 40 | -5.0 | -12.5 to +0.0 |
| S0 | M37 minus B2 | 40 | +0.0 | -17.5 to +17.5 |

Two independently fitted adapter/projection pairs share the pretrained model and base CNN. The within-family difference averages variants on each map before resampling maps. A zero-width interval can occur when all observed differences agree.

On pilot barrier map 430000 both M37 and B437 wrote “collect wood; place table; craft wooden pickaxe.” M37 produced “collect wood” on its first two dispatches and used DO twice, then RIGHT on the one-token dispatch. The teacher opens with UP around the barrier. B437 alternated RIGHT and DO. Both exhausted 128 actions. On the matching clear layout both crafted in five actions. The stage was appropriate, but the planner and action interface failed to select the first detour move.

#### Reader and inference audit

Across 100,761 observations, the HUD template returned unknown on 2,187. Disagreements with the evaluator contract (exact count at 0–3, unknown above three): 0. Only the pixel-derived value entered the readout arms.

An independent CPU replay of the old warm-up found that changing the inventory scalar from weakly typed to explicit int32 triggered a new JAX step compilation taking 7.18 s. Repeating the signature took 1.77 ms. This reproduces a mechanism for large stalls. The historical T4 stall did not record its compiler signature. The current runner warms three steps from a restored state per family. The timing CSV reports component durations including their synchronization. Explicit CUDA barrier time, when measured, is included in the enclosing preprocessing and vision durations. Other synchronous transfers are charged to their producing component.

| Ordinary controller | Episodes | Mean startup s | Typical median ms | Typical p95 ms | Worst wait ms | Thought calls | Tokens |
|---|---|---|---|---|---|---|---|
| B1 | 50 | 0.000 | 4.6 | 5.4 | 2151.2 | 0 | 0 |
| B2 | 50 | 0.000 | 4.5 | 5.5 | 175.0 | 0 | 0 |
| B3 | 50 | 0.000 | 4.5 | 5.4 | 111.0 | 0 | 0 |
| B2-count | 50 | 0.000 | 4.6 | 5.7 | 208.8 | 0 | 0 |
| B4 (37) | 40 | 1.928 | 842.3 | 1200.6 | 8356.5 | 0 | 0 |
| M (37) | 40 | 0.567 | 493.9 | 942.8 | 1313.6 | 1011 | 2387 |

Exact teacher move agreement on visited frames. These counterfactual actions were scored at dispatch. Multiple moves can reach the same milestone.

| Family | Adapter | Thought dispatches | Gained vs h0 | Lost vs h0 | Gained vs CNN | Lost vs CNN |
|---|---|---|---|---|---|---|
| S0 | M (37) | 1011 | 13 | 14 | 35 | 14 |

Returned T4 worker ledgers sum to 0.708 device-hours including setup. Job 18 failed returning its archive and ledger, so its exact additional GPU time is unknown. Its development maps and profiling commands were resubmitted in shards. No RTX 5090 use. The initial pilot-based forecast including shard overhead was 10.30 T4-hours. VM episode-wall time sums to 0.146 hours, exclusive of warm-up, data generation and fitting.

#### Public reference

The released 512-wide PPO-RNN has a broad survival objective and one billion environment frames of training. It reads local symbolic state with explicit inventory. The pinned release reports 18.78 first-life reward over 256 environments. The matched tool-completion denominator is independent of that metric.

Public rollout pending. The pinned release metadata and compatible restore function were retrieved. The VM could not fetch the two Orbax data blobs from the Hugging Face storage CDN. Their SHA-256 digests begin 25bead7246dc and f2e86dd7454e. No public trajectory or native reproduction is available for comparison.

The reset audit found different initial RGB views on all 50 S2 pairs and identical initial views on all 50 S3 pairs. A policy cannot distinguish the two S3 paths from the start frame alone. The route diagnostics count dead-end exposure only once the obstructing location enters the local field of view. All 530 states matched their manifest hashes. The symbolic input was verified as 1,345 float32 values. Reset audit

#### Outstanding locked trajectories

| Setting | Controller | Returned | Declared |
|---|---|---|---|
| S0 | B4 (37) | 40 | 50 |
| S0 | M (37) | 40 | 50 |
| S0 | B4 (91) | 0 | 50 |
| S0 | M (91) | 0 | 50 |
| S1 | B4 (37) | 0 | 80 |
| S1 | M (37) | 0 | 80 |
| S1 | B4 (91) | 0 | 80 |
| S1 | M (91) | 0 | 80 |
| S2 | B4 (37) | 0 | 40 |
| S2 | M (37) | 0 | 40 |
| S2 | B4 (91) | 0 | 40 |
| S2 | M (91) | 0 | 40 |
| S3 | B4 (37) | 0 | 40 |
| S3 | M (37) | 0 | 40 |
| S3 | B4 (91) | 0 | 40 |
| S3 | M (91) | 0 | 40 |

Shards that failed to start or return data have no measured outcome. The table uses all returned maps for each arm. Queue outcomes and device ledgers

**Current decision.** Use h0 as the simpler language-controller reference and retain the count-conditioned CNN as the ordinary-task baseline. On the returned matched maps extra tokens added no net completions. Keep the 3/3/1 schedule experimental until route-grounded adaptation improves reserved-map outcomes. The revision trainer is implemented; its checkpoint and confirmation scores are pending.

#### Artifacts

Raw episode index · All completion curves · Paired custom effects · Route diagnostics · Replay selection and sources · Model manifest · Frozen protocol · Run commands

---

## Record 12 · checkpoint/night/COURSE_CHECKPOINT.md

### Course checkpoint — grounded thought and action in Craftax Classic

**Team** [Member 1] · [Member 2] · [Member 3] · [Member 4]

We test whether generating a short instruction improves native wooden-pickaxe completion over the same planner at its prompt state. A learned projection adds the adapted SmolVLM state to the 17 logits of a pixel behavior-cloning policy. Our primary schedule generates up to three, three and one new tokens before successive actions. The updated game frame and previous executed action enter each new thought segment.

We froze 530 native state snapshots and verified custom routes with a teacher. The benchmark has 408 returned development and 980 returned locked trajectories. Each policy plays from identical restored states. The count reader reports unknown outside its verified range. The local symbolic PPO reference has a different objective and representation.

| Locked controller | Ordinary wood, 128 | Clear route | Blocked route |
|---|---|---|---|
| B1 | 40/50 | 0/20 | 0/20 |
| B2 | 38/50 | 0/20 | 0/20 |
| B3 | 44/50 | 19/20 | 0/20 |
| B4 (37) | 35/40 | pending | pending |
| M (37) | 33/40 | pending | pending |
| B4 (91) | pending | pending | pending |
| M (91) | pending | pending | pending |

On pilot map 430000 the language agent named the correct stage and crafted on the clear route. With the visible barrier it repeatedly interacted or moved toward water for 128 actions. A directional instruction grounded in the current screen is a concrete training target. Both layout variants use standard Craftax mechanics.

On 40 common ordinary maps the count-conditioned CNN crafted 36 tools, h0 crafted 35, and the 3/3/1 schedule crafted 33. Keep h0 as the language reference while the matched route comparison is incomplete.

**Remaining course schedule.** Week 1 freezes controls and closes the public restoration check. Week 2 evaluates the targeted adapter and refitted projection on reserved maps. Week 3 tests timing and reviews matched failures. Week 4 freezes the final system for official evaluation and presentation.

Full evaluation, figures and methods
