# Which model chose the Craftax action?

On one cached training frame the original pixel CNN chose to move left. Adding the saved correction from SmolVLM changed its choice to placing a table, which was the teacher's move. The token was supplied by the teacher. In the native seed 3000 replay, the first generated token preserved the CNN’s correct placement. A second token on the same frame changed the action to RIGHT. The five ordinary wooden-pickaxe episode outcomes agreed with the CNN alone, map for map. [Returned replay](metrics/partial-plan/REPLAY.md)

## Model manifest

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

A *score* here is a number used to rank choices. The largest wins. A *stage* such as gathering wood can require several different moves. A *token* is one piece of text and can be smaller than a word. Full component hashes, submitted entry points, processor settings and the archived ridge weights are available in the checkpoint. [Submitted revisions](metrics/decision-audit/bundles.json) · [Processor manifest](metrics/decision-audit/processor.json) · [Ridge weights](metrics/decision-audit/dev/scene-ridge.npy)

## Numerical decision trace

| Map, goal, tick | Previous move and teacher | Last token and vector | Original CNN top three | Corrections for those moves | Combined top three and dispatch |
|---|---|---|---|---|---|
| Training 2000, wooden pickaxe, 7 | DO → PLACE_TABLE | Teacher stage “place table”, prefix index 1, token 2361 “place”, final layer (576,) | LEFT 7.229, PLACE_TABLE 7.150, RIGHT 5.249 | LEFT −0.801, PLACE_TABLE +3.880, RIGHT −0.580 | **PLACE_TABLE 11.029**, LEFT 6.429, RIGHT 4.670 |

The saved RGB hashes to bab32497052d02d788ae4e31886619519a83673b40f4d160e670439319fe4cdd. The processor produces a tensor shaped (1, 17, 3, 512, 512), containing one image represented by 17 views. Job 3 stored the selected vector as FP16. We recovered the teacher text by joining the cached frame to its matching training transition. The prefix prompt included a short list generated from the episode's first frame. The archive omitted that list and the full prompt IDs. The machine record marks the missing text and preserves the prompt template. Job 11 returned a fresh greedy reconstruction. [Cache replay](jobs/t4-11/results/cache-replay.json) The zero correction and independent checkpoint reload each changed the base scores by exactly 0. Reload tolerance was an absolute 0.000001. Run `.venv/bin/python -m checkpoint.decision_audit`. [RGB](metrics/decision-audit/cached.png) · [Decision, hashes and all 17 scores](metrics/decision-audit/cached-decision.json)

For a development illustration, seed 3000 at tick 1 had just placed a table and had one wood. The teacher's stage was “craft wood pickaxe” and the immediate action was MAKE_WOOD_PICKAXE. The original CNN ranked that move first at 8.347, then LEFT at 4.471 and RIGHT at 2.498. The returned cache supplies no SmolVLM vector for this frame. The development record preserves the CNN prediction separately. [Frame](metrics/decision-audit/dev/3000-post.png) · [Development decisions](metrics/decision-audit/dev/cases.json)

## What information reached the vision model?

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

The native stage result reuses job 5 decisions matched by frame hash, goal, question and ordered choices. It got 0/12 complete pairs on seeds 3008–3019 as well. Job 9’s binary count prompt returned zero for every original screen and HUD crop. Adding the simulator count to the stage prompt produced a crafting choice on all 16 frames. [Paired results](metrics/partial-plan/PAIRED.md)

Job 3's older five-candidate count prompt got 7/8 empty and 0/8 supplied cases correct, including one “2” on an empty start. The fresh binary count query has a different prompt and candidate set. [Returned stage predictions](metrics/decision-audit/native-stage.json) · [Historical five-candidate scores](metrics/partial-plan/perception.json)

On seed 3000 the native and enlarged full frames both produced 17 processor views. The mean absolute difference between their normalized tensor entries was 0.046 for zero wood and 0.048 for three wood. The higher-native-resolution differences were 0.093 and 0.097. HUD alone produced five views. The fixed scene-plus-HUD layout produced 13. These comparisons establish that the inputs changed. All tested stage formats missed both halves of all 12 additional development pairs. The native image won the predeclared tie-break and again missed both halves of eight unused pairs. [Development and confirmation](metrics/partial-plan/PAIRED.md) [Before and after processing](metrics/decision-audit/views/) · [Tensor shapes, differences and hashes](metrics/decision-audit/views/tensors.json)

## Does the previous move explain the stage switch?

The earlier runs saved frame hashes and action histories. We reconstructed the post-placement states, checked the frame hashes, and saved restorable state files. On each of the 20 maps, immediate MAKE_WOOD_PICKAXE earned the native achievement. Keeping the game paused and changing only PLACE_TABLE to NOOP changed the full-screen ridge planner from “craft wood pickaxe” to “collect wood” on **20/20** maps. Executing a real NOOP also gave 0/20 correct post-placement stages, with crafting still immediately possible on all maps. The score swap isolates dependence on the previous-action field. [Six scores for each input and map](metrics/decision-audit/dev/swap.json) · [Real NOOP trajectories](metrics/scene-pairs-noop.json)

| Frozen decision group | Teacher stage | Original CNN correct immediate move |
|---|---|---:|
| Zero-wood reset | Collect wood | 17/20 |
| Three-wood reset | Place table | 5/20 |
| One wood before placement | Collect wood | 16/20 |
| One wood just after placement | Craft wood pickaxe | 19/20 |
| Same post-placement state after one real NOOP | Craft wood pickaxe | 16/20 |
| Ordinary original-CNN rollout at tick 4 | Collect wood | 19/20 |

All 120 planned decisions qualified. For navigation we accepted an alternative first move if a cloned game followed by the teacher reached the same stage milestone within the teacher's own action count, up to 16 moves. Terminal crafting is an explicit action label. The 20 ordinary rollout frames are a separate sample. [Locked seeds and counts](metrics/decision-audit/seed-manifest.json) · [Per-frame labels and CNN scores](metrics/decision-audit/dev/cases.json)

## What the native token test measured

The primary interface uses the original 63 × 63 input on every arm, matching the projection's training distribution. The short list is generated greedily with a 20-token cap. The model receives the current frame and that list. At h0 it has read the prompt, including the list. At h1 and h2 it has also consumed the first and second tokens of one greedy continuation. The control adds zero to the CNN scores. The run records accessible prefix lengths, early stopping, corrections and regressions, timings after warm-up and separate causal replay checks. Map-level resampling estimates the uncertainty of the paired h2 minus h1 accuracy difference within each decision group. Richer text or stage interfaces depend on the result of this fixed-weight comparison.

In the moving game, T generates and consumes one token while the game is paused. A applies the same CNN and latest planner vector to the current frame, then advances the game. When T resumes on a changed frame, the runner rebuilds its image prompt and replays the prefix. The model caches image features on an unchanged frame and recomputes the language sequence each call. The moving test starts a new continuation after an end token. TATA and TTAA each allocate 32 tokens and 32 actions per map. TAA allocates 16 tokens and 32 actions. All use the same eight seeds and matched game randomness. Each event records the current frame hash and the action records the frame on which the planner last thought. [Frozen-model runner](token_audit.py)

Across 120 development decisions, CNN / h0 / h1 / h2 yielded 92 / 89 / 95 / 83 acceptable moves. On 48 fresh decisions they yielded 40 / 42 / 44 / 39. Relative to h1, h2 corrected one and spoiled 13 on development, then corrected zero and spoiled five on confirmation. The added h2 forward pass on a cached frame took a median 36.8 ms on development and 36.9 ms on confirmation. In ordinary rollouts with 32 actions available, TATA and TTAA each crafted on 7/8 maps, and TAA crafted on 6/8. Seed 3012 accounted for the TTAA versus TAA success difference. [Group counts, delays, replay joins and per-map outcomes](metrics/partial-plan/PAIRED.md)

## Queue and remaining measurements

| Job | Submitted experiment | Evidence of execution | Returned files |
|---|---|---|---|
| 7 | Pixel PPO throughput and training | Passed | [Training ledger and evaluation](jobs/t4-7/results/). At 131,072 training steps the policy crafted on 0/20 ordinary wooden-pickaxe maps and 0/20 stone-transfer maps. |
| 8 | Native CNN plus projection with real SmolVLM tokens | Passed | [Replay with per-event frames](metrics/partial-plan/REPLAY.md) · [Episode traces](metrics/partial-plan/episodes.json). From ordinary resets the agent crafted on 3/5 wooden maps and 0/5 stone maps. |
| 9 | Frozen SmolVLM binary inventory probes | Passed | [Returned measurements](metrics/partial-plan/PAIRED.md) |
| 10 | Reset formats, placement forks and selected-input stage rollouts | Passed | [Returned measurements](metrics/partial-plan/PAIRED.md) |
| 11 | Fixed-frame h0/h1/h2, moving schedules and image formats | Passed | [Returned measurements](metrics/partial-plan/PAIRED.md) |
| 12 | Generated versus fixed list with the pixel-derived count | Passed | [Returned measurements](metrics/partial-plan/PAIRED.md) |
| 13 | Recover replay prefixes and profile serial versus overlapping inference | Passed | [Replay predictions](metrics/partial-plan/REPLAY.md) · [Measured latency](metrics/partial-plan/PAIRED.md) |
| 14 | Generation prompt, cap and stopping audit | Passed | [Raw continuations and prompt IDs](jobs/t4-14/results/raw.jsonl) |
| 15 | Fixed-window language adaptation, projection refits, fresh decisions and complete episodes | Passed | [Schedule-conditioned report](metrics/schedule-adaptation/REPORT.md) · [Ordinary-start replay](metrics/schedule-adaptation/ordinary-7200.gif) |
| 16 | Matched short-prefix substitutions, native length extension and independent frozen-head repeat | Passed | [Paired causal substitutions and repeat results](metrics/schedule-adaptation/REPORT.md) |

Job 12 compared generated and fixed high-level lists using identical short-instruction generation, pixel readout and CNN weights. Both arms crafted on the same seven of eight ordinary maps and all eight supplied maps. Both probes chose “craft wood pickaxe” on all 32 tested openings, including every one-wood scene before placement. Relative to the recipe, the generated list corrected one first move in each of the four groups and spoiled zero. Generated outputs were a single numeral on 30/32 starts, “0.” on one and “Gone.” on one. Generating the list took a median 0.881 s. The inventory reader returned the correct count on 394/394 learner observations. [Per-map subgoals and moves](metrics/partial-plan/PAIRED.md) · [Exact lists and traces](jobs/t4-12/results/plan-pairs.jsonl)

Job 11 reserves 6400–6407 for format confirmation and 6500–6507 for token confirmation. Job 12 uses development seeds 3008–3015, one thought per action and up to 32 actions per rollout. Each arm receives the current pixel-derived count. A separate stage-choice probe at the opening records what the model selects given its list. The CNN acts on the generated short-token vector. The simulator count is logged for scoring. [Job 12 runner](plan_comparison.py) · [Live coordinator](../gpu-queue/status.json)

As a separate nonempty-slot diagnostic, the pixel-template reader distinguished one versus three on 20/20 development pairs using only the two candidate templates. Both frames came from the same reset and both showed a wood icon. This measures template matching with the installed renderer. Frozen SmolVLM's numeral-reading accuracy on nonempty slots remains unmeasured. [Distances and predictions](metrics/decision-audit/template-nonempty.json)

On ordinary wooden-pickaxe teacher episodes for development seeds 3000–3019, the existing ten-template reader received the native 63 × 63 RGB frame at reset and after every action through success. All 20 episodes reached the achievement. Scoring against the simulator inventory gave 69/69 correct at zero wood, 79/79 at one, 72/72 at two and 22/22 at three. These are frame counts from 20 trajectories. The test covers the inventory range encountered on this teacher route with the installed renderer. [Reader](wood_inputs.py) · [Teacher](tasks.py)
