# Wooden-pickaxe replay on seed 3000

Job 8 ran frozen SmolVLM-256M-Instruct at revision `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` with the original pixel CNN and its saved additive hidden-state projection. Ten teacher actions brought the ordinary map to its first table-placement decision. The scheduled agent then took four actions on each branch. Both branches received the native 63 × 63 image.

Both branches generated the exact initial list `" 1. 2. 3. 4. 5. 6. 7"`. The quotes preserve the leading space. List generation took 7.669 s for TATA and 1.406 s for TTAA in run order.

| Seed 3000 opening | CNN alone | After one token | After two tokens | Crafted within four actions |
|---|---|---|---|---|
| Alternate thought and action | PLACE_TABLE | PLACE_TABLE | — | Yes, action 2 |
| Think twice then act twice | PLACE_TABLE | — | RIGHT | No |

The second thought appended token 33 to token 216 on the unchanged frame. Its vector was ready 70 ms after the first vector. The next action used that prefix, and the following action reused it on frame 1. Planning resumed on frame 2 with both tokens in the prompt. Each thought re-encoded a changed frame and carried the prefix forward. The trace includes tokens emitted after an end marker. The returned trace stores prefix IDs, actions and frame hashes. The model’s hidden vectors and 17 action logits were not saved for these events.

[Side-by-side animation](schedules.gif) · [Returned event log](trace.json)

## TATATATA

| Event | Current frame | New token ID | Prefix consumed by controller or planner | CNN alone | Executed move | Resulting frame |
|---|---|---:|---|---|---|---|
| T | [0](TATATATA-frame-0.png) | 216 | " " | — | — | — |
| A | [0](TATATATA-frame-0.png) | — | " " | PLACE_TABLE | PLACE_TABLE | [1](TATATATA-frame-1.png) |
| T | [1](TATATATA-frame-1.png) | 33 | " 1" | — | — | — |
| A | [1](TATATATA-frame-1.png) | — | " 1" | MAKE_WOOD_PICKAXE | MAKE_WOOD_PICKAXE | [2](TATATATA-frame-2.png) |
| T | [2](TATATATA-frame-2.png) | 49279 | " 1<end_of_utterance>" | — | — | — |
| A | [2](TATATATA-frame-2.png) | — | " 1<end_of_utterance>" | LEFT | LEFT | [3](TATATATA-frame-3.png) |
| T | [3](TATATATA-frame-3.png) | 2 | " 1<end_of_utterance><&#124;im_end&#124;>" | — | — | — |
| A | [3](TATATATA-frame-3.png) | — | " 1<end_of_utterance><&#124;im_end&#124;>" | LEFT | DOWN | [4](TATATATA-frame-4.png) |

## TTAATTAA

| Event | Current frame | New token ID | Prefix consumed by controller or planner | CNN alone | Executed move | Resulting frame |
|---|---|---:|---|---|---|---|
| T | [0](TTAATTAA-frame-0.png) | 216 | " " | — | — | — |
| T | [0](TTAATTAA-frame-0.png) | 33 | " 1" | — | — | — |
| A | [0](TTAATTAA-frame-0.png) | — | " 1" | PLACE_TABLE | RIGHT | [1](TTAATTAA-frame-1.png) |
| A | [1](TTAATTAA-frame-1.png) | — | " 1" | RIGHT | RIGHT | [2](TTAATTAA-frame-2.png) |
| T | [2](TTAATTAA-frame-2.png) | 30 | " 1." | — | — | — |
| T | [2](TTAATTAA-frame-2.png) | 216 | " 1. " | — | — | — |
| A | [2](TTAATTAA-frame-2.png) | — | " 1. " | RIGHT | RIGHT | [3](TTAATTAA-frame-3.png) |
| A | [3](TTAATTAA-frame-3.png) | — | " 1. " | UP | RIGHT | [4](TTAATTAA-frame-4.png) |

## From the ordinary reset

The same map also has a full episode starting at zero wood. The alternating agent missed the pickaxe within 32 actions. The replay shows the current and resulting frame at every event. Each input frame was reconstructed from the recorded seed and action history and verified against the returned RGB hash. [Ordinary seed 3000 replay](ordinary-3000.gif) · [Episode records](episodes.json)

Across the five ordinary wooden-pickaxe episodes, the projected controller succeeded on seeds 3001, 3002 and 3004 and missed on 3000 and 3003. The original CNN alone had the same five outcomes. The placement replay establishes that token timing can change a move. These full episodes give no gain in pickaxe success on the five matched maps. [CNN episode records](../cnn-ordinary.json)

On the ordinary episode, job 11 matched both frame 0 and frame 4 by RGB hash and previous move. The CNN alone, h0, h1 and h2 all chose LEFT on both frames. The job 11 fixed-frame protocol regenerated the list on the current frame. Its predeclared cases did not include the teacher-initialized placement opening. [All six groups and the moving-game comparison](PAIRED.md)

## Recovered prefix predictions on the placement replay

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

[All 17 scores for each evaluated condition](../../jobs/t4-13/results/placement-replay.jsonl)
