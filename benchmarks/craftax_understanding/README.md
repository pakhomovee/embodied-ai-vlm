# Craftax Classic understanding benchmark v1

The benchmark tests whether a model can read a game screen, predict a one-step outcome from pixels, and make the same prediction when the relevant state is supplied in words. The released [dataset](../../exports/craftax-understanding-v1/) runs independently of the viewer, saved episodes and model provider.

## Protocol

| Split | New world seeds | Matched pairs | Screens | Questions |
|---|---:|---:|---:|---:|
| Development | 18 | 18 | 36 | 108 |
| Test | 36 | 36 | 72 | 216 |

Use development data to choose prompts or inference settings. Evaluate test examples independently with fresh context, no demonstrations, no recipe guide and no feedback between answers. The test split holds out world seeds and rendered scenes. It uses the same mechanics and question templates as development, and its answer key is public for offline scoring. Each individual mechanic has two independent test pairs. Treat per-mechanic results as diagnostics. The pooled scores have broader coverage.

Each world contributes a pair of controlled, mob-free states rendered by Craftax Classic 1.7.0. Both members share the same surroundings, distractors, facing and inventory except for the manipulated prerequisite. For example, the table-cost pair changes wood from one to two. The station-range pair moves a table from a two-tile diagonal offset to an adjacent diagonal. A real environment step from each state supplies the outcome label. The builder checks that each pair contains one successful outcome and one unsuccessful outcome, that screenshots are distinct, and that no screenshot occurs in both splits.

Each screen produces three independent requests:

| Track | Input | Answer |
|---|---|---|
| Perception | Screenshot | Facing direction, exact count of a named item, and the block in each cardinally adjacent cell |
| Visual mechanics | Screenshot and an action | Would this action produce the specified effect now? |
| Stated mechanics | Same question plus inventory, vitals, facing tile and station availability in text | Same boolean judgment |

The held-out perception questions include 288 individual neighboring tiles across 11 block types. The class breakdown exposes rare types and directional biases. A model receives the actual inventory item name in the question. Block names are supplied as a vocabulary. Pixel input uses the viewer's nearest-neighbor PNG rendering.

| Domain | Tested distinctions |
|---|---|
| Movement | Stepping onto a path versus into a tree |
| Harvesting | Chopping trees, mining stone and coal with a wooden pickaxe, iron with a stone pickaxe, diamond with an iron pickaxe |
| Survival | Drinking from water, eating ripe plants, sleeping below full energy |
| Construction | Table cost and placement surface, furnace cost, putting stone in water, planting a sapling on grass |
| Crafting | Table range including diagonals, materials for a stone pickaxe, furnace range for an iron pickaxe, coal requirement for an iron sword |

Scores apply to immediate, deterministic outcomes in these constructed states. Combat, long-horizon planning, spontaneous descriptions and generalization to unseen rules need separate evaluations.

## Run or score a model

Run from the repository root. Generation uses the pinned [environment dependencies](../../craftax_pilot/requirements.txt). The included dataset and offline scorer can be used without JAX or a GPU.

```bash
data=exports/craftax-understanding-v1
mkdir -p "$data/runs"
runner=benchmarks.craftax_understanding.evaluate

# Independent requests to the local InternVL scene-probe service, saving raw replies.
.venv/bin/python -m "$runner" run "$data" "$data/runs/my-dev.jsonl" --split dev
.venv/bin/python -m "$runner" score "$data" "$data/runs/my-dev.jsonl" --split dev

# Use a fresh output name for another model or configuration.
.venv/bin/python -m "$runner" run "$data" "$data/runs/my-test.jsonl" --split test
.venv/bin/python -m "$runner" score "$data" "$data/runs/my-test.jsonl" --split test
```

The included adapter uses the loopback InternVL service at port 18766, greedy decoding and quarter-step visual positions by default. Use `--stride 1` for standard positions. `--limit N` limits new calls in one invocation. Repeating the command resumes from saved answers with the same model, endpoint, input checksum, track and position setting. Use `--track perception`, `--track visual_mechanics` or `--track stated_mechanics` for a single track.

For another model, read only the chosen split's `*.questions.jsonl` and PNGs. Send the prompt verbatim, attach the image when present, and save one prediction per ID. The following illustrates the two answer shapes. Use actual question IDs in the prediction file.

```jsonl
{"id":"<perception id>","answer":{"facing":"left","count":1,"up":"grass","right":"stone","down":"path","left":"tree"}}
{"id":"<mechanics id>","answer":{"yes":false}}
```

The scorer joins by ID and rejects duplicates and foreign IDs. Required fields must have the correct JSON types. Tile and direction strings are case-insensitive, with spaces and hyphens normalized to underscores. Missing answers, unreadable responses and omitted fields receive zero credit. The InternVL adapter accepts a plain JSON object or a final fenced JSON object. Raw replies and timing remain in its prediction log.

## Interpret the scores

- **Field accuracy** gives credit separately for inventory, facing and each neighbor. The scorer reports empty and occupied inventory slots separately, per-block recall, and mean recall across observed block classes.
- **Scene exact match** requires every required field to be correct. For a mechanics track there is one boolean field.
- **Pair accuracy** requires correct answers on both members. Each mechanic has four test scenes from two world seeds. An always-yes or always-no mechanics policy gets 50% scene accuracy and 0% pair accuracy.
- **Coverage** reports submitted records and records with all required fields of the requested types. The denominator for accuracy always includes the full selected split and track.

Scoring writes a Markdown scorecard, summary JSON and field-level CSV alongside the predictions. The scorecard compares both input conditions on the same scenes. The CSV includes case IDs, pair IDs and image paths for tracing individual errors. `majority` generates a model-free comparison using each field's most frequent development answer. It uses lexicographic JSON ordering to break ties.

```bash
python -m "$runner" majority "$data" /tmp/craftax-majority.jsonl --split test
python -m "$runner" score "$data" /tmp/craftax-majority.jsonl --split test

# Rebuild from source and compare with the released file fingerprints.
.venv/bin/python -m benchmarks.craftax_understanding.build /tmp/craftax-understanding-v1
cmp "$data/manifest.json" /tmp/craftax-understanding-v1/manifest.json
python -m unittest benchmarks.craftax_understanding.test_benchmark
```

The [manifest](../../exports/craftax-understanding-v1/manifest.json) fingerprints both question sets and answer keys. SHA-256 image filenames identify the precise PNG bytes. 
