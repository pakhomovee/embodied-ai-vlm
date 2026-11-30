# Wooden-pickaxe paired results

[Seed 3000 native replay](REPLAY.md)

## Job 9 paired-smol

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| count | 8 | 0 | 0 | 8 |
| count_crop | 8 | 0 | 0 | 8 |
| stage | 0 | 0 | 0 | 8 |
| stage_given_count | 0 | 0 | 0 | 8 |

## Job 10 reset

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| screen | 0 | 0 | 0 | 12 |
| crop | 0 | 0 | 0 | 12 |
| reader | 0 | 0 | 0 | 12 |
| given | 0 | 0 | 0 | 12 |
| rule | 0 | 0 | 0 | 12 |

## Job 10 confirmation

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| reader | 0 | 0 | 0 | 8 |

Job 10 selected the pixel reader on the count tie-breaker. All five formats scored zero complete stage pairs on development. The reader returned both counts correctly on all 12 development and all eight confirmation pairs.

## Native-image placement forks on seeds 6200–6219

| Controller | Acceptable opening move | Corrected vs preceding controller | Spoiled | Median incremental prefix time |
|---|---:|---:|---:|---:|
| CNN | 9/20 | — | — | — |
| h0 | 7/20 | 1 | 3 | 897.4 ms |
| h1 | 16/20 | 9 | 0 | 35.6 ms |
| h2 | 7/20 | 0 | 9 | 34.5 ms |

All 20 openings were reconstructed and verified against their returned frame hashes and previous actions. Equivalent navigation moves were scored with the predeclared milestone test. The second token spoiled nine openings and corrected zero. [Per-map actions](job10-fork-actions.json)

## One wood with the job 10 stage-conditioned expert

| Scene | Correct stage | Acceptable first move | Both | Maps |
|---|---:|---:|---:|---:|
| before | 0 | 12 | 0 | 20 |
| post | 7 | 18 | 7 | 20 |

Job 10 fed the selected stage ID to the gated expert. Job 12 uses the original CNN and token projection.

## Job 11 development stage choices

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| native | 0 | 0 | 0 | 12 |
| enlarged | 0 | 0 | 0 | 12 |
| full_with_hud | 0 | 0 | 0 | 12 |
| native16 | 0 | 0 | 0 | 12 |
| given | 0 | 0 | 0 | 12 |
| rule | 0 | 0 | 0 | 12 |

## Job 11 confirmation stage choices

| Condition | Zero correct | Three correct | Both correct | Complete pairs |
|---|---:|---:|---:|---:|
| native | 0 | 0 | 0 | 8 |

## Native token decisions on dev maps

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

## Native token decisions on confirmation maps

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


## Native moving-game outcomes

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

## Pixel-readout plan comparison

| Start | Maps | Fixed correct move | Generated correct move | Corrected | Spoiled | Both stages correct across each reset/fork pair* | Fixed / generated successes |
|---|---:|---:|---:|---:|---:|---|---|
| ordinary | 8 | 7 | 8 | 1 | 0 | 0 / 0 | 7 / 7 |
| supplied | 8 | 2 | 3 | 1 | 0 | — | 8 / 8 |
| before | 8 | 7 | 8 | 1 | 0 | 0 / 0 | 0 / 0 |
| post | 8 | 5 | 6 | 1 | 0 | — | 5 / 6 |

*Stage-pair entries give fixed then generated counts. Fork outcomes cover one action. Ordinary and supplied outcomes cover up to 32 actions.

### One-wood decisions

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

[Actual lists, token IDs, observations and episode outcomes](../../jobs/t4-12/results/plan-pairs.jsonl)

Pixel counts matched on 394/394 observations, including terminal frames. Median generated-list time was 0.881 s. The fixed list required zero model calls.

## Inference timing on the pixel-readout controller

| Frame | Timing pairs | Serial median | Overlap median | Median paired saving |
|---|---:|---:|---:|---:|
| reset0 | 10 | 903.2 ms | 885.9 ms | 18.7 ms |
| reset3 | 10 | 911.7 ms | 902.1 ms | 20.7 ms |

Ten warmed pairs per seed-3008 frame used alternating run order. Each call encoded the frame anew. The CPU CNN and T4 short-token branch ran concurrently, then combined scores before dispatch. The runner checked the token, action and logits against the reference on every run. Timings exclude reset-list generation and game stepping. [Timing records](../../jobs/t4-13/results/overlap.jsonl)
