# Craftax schedule-conditioned planner experiment

adapted37 generated both the exact remaining list and the short instruction on 34/48 fresh decisions. Correctness at h0 and h2 agreed on 48/48 comparable frames.
adapted91 generated both the exact remaining list and the short instruction on 34/48 fresh decisions. Correctness at h0 and h2 agreed on 48/48 comparable frames.

The primary generated-list and fixed-recipe agents executed identical action sequences on 8/8 full episodes. [Ordinary-start replay](ordinary-7200.gif)

The primary window has ten events, `TTTATTTATA`. Its three dispatches follow three, three and one thought slots. Each thought segment starts from the latest 63 × 63 frame, pixel-derived wood count, reset plan, and previous executed action. An end token closes the segment early. A second consecutive action reuses the latest vector while the CNN reads the updated frame.

## Generation check

On native seed 3008, the original list prompt filled the 20-token cap with a numbered skeleton on both reset frames. Adding the count made generation stop at an end-of-utterance token on all five tested scenes. Raising the count-conditioned cap to 64 reproduced all five outputs exactly. The concrete prompt and literal copying control also failed to produce the recipe. Prompt tokens include a single chat start, the image block, the user-turn terminator and the assistant suffix. [Raw prompts, outputs and stop IDs](../../jobs/t4-14/results/raw.jsonl) · [Generation settings](../../jobs/t4-14/results/generation-config.json)

## Training

378 action segments from training seeds 2000–2015 include ordinary demonstrations, supplied wood, one wood before and after placement, and a real post-placement NOOP. Each example includes its current RGB and previous executed action. The short targets are “collect wood”, “place table” and “craft tool”. The list target contains the remaining recipe steps. Grounding uses stage instructions without directional labels. The first verb of each short target fits in one token. [Demonstration segments](segments.json) · [Training and evaluation code](../../schedule_adapter.py) · [CNN-only trajectories](cnn-episodes.json)

Two independently initialized rank-8 LoRA adapters updated query and value projections in the last 12 language layers. The visual encoder, connector, rest of the backbone and original CNN remained frozen. Each fit used 480 balanced supervised updates. Short-text loss weights both the complete instruction and its dispatch prefix. Each arm received its own action projection, refitted from zero using CNN logits and both teacher and model-generated causal prefixes. Projection fitting gives extra weight to the state available at the scheduled action. The historical native-image projection and job 12 results are preserved.

The worker recorded 0.537 T4 process-hours including setup, feature extraction, fitting and evaluation. [Worker ledger](../../jobs/t4-15/results/ledger.json)

## Fresh decisions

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


## Generated language

| Arm | Exact remaining list | Exact short instruction | Correct first verb | Both zero / three stages | Both one-wood stages | Both one-wood stages with fixed recipe | Both before / post-NOOP with fixed recipe |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 0/48 | 0/48 | 0/48 | 0/8 | 0/8 | 0/8 | 0/8 |
| adapted37 | 34/48 | 34/48 | 34/48 | 8/8 | 1/8 | 8/8 | 0/8 |
| adapted91 | 34/48 | 34/48 | 34/48 | 8/8 | 1/8 | 8/8 | 0/8 |

Full-text matching trims surrounding whitespace and requires the target wording. For the fixed-recipe before / post-NOOP pair, both frames have one wood, the same previous NOOP and the same high-level text. The scene supplies the distinguishing input.

## Complete wooden-pickaxe episodes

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

Each schedule has the same 32-action cap on seeds 7200–7203. Later dispatch intervals include the preceding game step, observation and inference. Per-action timings and the first dispatch from reset are in the episode records. [Primary adapted replay from the first ordinary reset](ordinary-7200.gif)

## Instructions at actual dispatch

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

In both TAA and TTAA the primary adapted agent carried a placement instruction into all seven crafting moves. The CNN read the current image and crafted anyway. The ten-event schedule and TATA refreshed the thought for every move. Six additional frozen-TAA decisions on seed 7203 required returning to the table, a stage outside the three trained phrases. [Per-dispatch scoring and executed actions](rollout-stages.jsonl)

## Complete-episode CPU and T4 overlap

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

## Artifacts

- **frozen** [Decisions](../../jobs/t4-15/results/frozen/decisions.jsonl) · [Episodes and per-action timings](../../jobs/t4-15/results/frozen/episodes.jsonl) · [Action projection](../../jobs/t4-15/results/frozen/projection.npy)
- **adapted37** [Decisions](../../jobs/t4-15/results/adapted37/decisions.jsonl) · [Episodes and per-action timings](../../jobs/t4-15/results/adapted37/episodes.jsonl) · [Action projection](../../jobs/t4-15/results/adapted37/projection.npy) · [Language adapter](../../jobs/t4-15/results/adapted37/lora.pt)
- **adapted91** [Decisions](../../jobs/t4-15/results/adapted91/decisions.jsonl) · [Episodes and per-action timings](../../jobs/t4-15/results/adapted91/episodes.jsonl) · [Action projection](../../jobs/t4-15/results/adapted91/projection.npy) · [Language adapter](../../jobs/t4-15/results/adapted91/lora.pt)

## Independent matched repeat

| Training seed | Frozen h0 / h1 / h2 | Adapted h0 / h1 / h2 | h1 moves gained / lost after adaptation | h2 moves gained / lost |
|---:|---|---|---:|---:|
| 37 | 45/48 · 45/48 · 44/48 | 45/48 · 44/48 · 45/48 | 1 / 2 | 2 / 1 |
| 91 | 45/48 · 44/48 · 44/48 | 44/48 · 43/48 · 44/48 | 1 / 2 | 1 / 1 |

The repeat frozen projection crafted on 3/4 ordinary starts and 4/4 supplied starts under the primary schedule.

## Instruction substitution on fixed frames

The primary adapted checkpoint was reloaded and reproduced all generated short IDs and moves on the 48 decisions. Each frame then received all three two-token instructions with the original plan and previous action. The simulator label identified the teacher-matched instruction for scoring. The other two interventions each contribute one outcome per frame.

| Forced instruction | Frames × instructions | Correct at first token | Correct at second token |
|---|---:|---:|---:|
| Teacher-matched | 48 | 45/48 | 44/48 |
| Other two | 96 | 78/96 | 88/96 |

At token 1, substituting the teacher-matched prefix for each alternative corrected 14 and spoiled 2 of 96 paired comparisons (two per frame).

At token 2, substituting the teacher-matched prefix for each alternative corrected 3 and spoiled 3 of 96 paired comparisons (two per frame).

Changing the forced text changed the predicted move on 13/48 frames after one token and 8/48 after two. This tests sensitivity to the specific instruction tokens with model parameters and scene held fixed. [Per-frame interventions](../../jobs/t4-16/results/intervention.jsonl)

Across the 16 reset confirmation frames, median initial vision preparation took 0.767 s and median list decoding after vision preparation took 0.477 s. All decoded IDs matched the original adapted run. [Startup timings](../../jobs/t4-16/results/startup.jsonl)

The frozen native prompt was also rerun at 64 tokens. On reset0 it returned ' 1. 2. 3. 4. 5. 6. 7. 8. 9. 10.<end_of_utterance>' and on reset3 it returned ' 1. 2. 3. 4. 5. 6. 7. 8. 9. 10.<end_of_utterance>'. [Untrimmed continuations](../../jobs/t4-16/results/native64.jsonl)

[Repeat frozen decisions](../../jobs/t4-16/results/frozen91/decisions.jsonl) · [Repeat frozen episodes](../../jobs/t4-16/results/frozen91/episodes.jsonl) · [Repeat projection](../../jobs/t4-16/results/frozen91/projection.npy)
