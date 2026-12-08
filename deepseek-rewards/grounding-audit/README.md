# Grounding audit of Qwen’s 8B Craftax replays

Across 11 games and nine distinct seeds, 205 of 648 turns (31.6%) had at least one retained spatial contradiction. Tree claims were contradicted on 141 turns (21.8%). The 229 retained propositions include repeated assertions on successive turns. This is a count of affected decisions in these recordings, not a population error rate.

| Thinking cap | Seed | Turns | Turns flagged | Turns with tree errors |
|---:|---:|---:|---:|---:|
| 1,024 | [0](../replays-8b/cap1024-seed0.mp4) | 60 | 0 | 0 |
| 1,024 | [1](../replays-8b/cap1024-seed1.mp4) | 60 | 18 | 18 |
| 1,024 | [2](../replays-8b/cap1024-seed2.mp4) | 60 | 39 | 0 |
| 1,024 | [3](../replays-8b/cap1024-seed3.mp4) | 60 | 16 | 16 |
| 1,024 | [4](../replays-8b/cap1024-seed4.mp4) | 48 | 15 | 9 |
| 1,024 | [5](../replays-8b/cap1024-seed5.mp4) | 60 | 16 | 8 |
| 1,024 | [6](../replays-8b/cap1024-seed6.mp4) | 60 | 15 | 6 |
| 1,024 | [7](../replays-8b/cap1024-seed7.mp4) | 60 | 26 | 26 |
| 1,024 | [8](../replays-8b/cap1024-seed8.mp4) | 60 | 35 | 34 |
| 8,192 | [0](../replays-8b/cap8192-seed0.mp4) | 60 | 7 | 6 |
| 8,192 | [1](../replays-8b/cap8192-seed1.mp4) | 60 | 18 | 18 |

## Evidence and counting rules

DeepSeek Flash received the complete recorded thought on each target turn and up to ten consecutive original pre-action images and action labels ending on that turn. It extracted up to three concrete spatial assertions about visible objects or the current facing direction. Literal searches also captured explicit tree quadrants and facing-target phrases that the extractor could weaken or overlook. No future observations were supplied.

Every game was replayed from its seed and actions using the installed Craftax-Classic harness on CPU. All 648 regenerated pre-action images matched the recorded PNGs pixel for pixel. Spatial predicates were checked against the corresponding 7 × 9 visible terrain grid, mob positions, and player orientation. Cardinal directions allow an entire half-plane. Diagonals require both signs. F denotes the directly faced tile. ADJ includes all eight neighboring tiles. The screen coordinate convention is rightward x and downward y.

A second DeepSeek pass checked disputed propositions against the complete thought, without the images or simulator answers. The final CSV uses an additional conservative text filter requiring an exact quoted fragment, explicit object and directional language where applicable, positive assertions and checks for hedges, conditionals and changes of reference. Equivalent predicates within a turn count once. In the CSV, actual_object_offsets are visible-map offsets from the player; for FACING use actual_facing instead. Terrain under the player or a mob alone was treated as inconclusive.

DeepSeek can misinterpret language, and broad regions can agree even if the exact target is wrong. The count excludes speculative and unverifiable claims and does not exhaustively cover perception, inventory, planning, or causation. A turn without a retained flag is not certified correct. Ten games were capped at 60 turns and one ended at 48. Treat differences by seed or cap descriptively.

## Inspection files

[Counted claims with quotes and map evidence](flagged-claims.csv) · [Per-turn first-stage and adjudication labels before the final conservative filter](results.jsonl) · [Visible simulator states](visible-states.jsonl) · [DeepSeek extraction prompt](audit.py) · [Verification rules](verify.py) · [Final counting filter](report.py)
