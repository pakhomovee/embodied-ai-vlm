# Home Wall • copy a wall and repair it

This extends [Home Copy](home-copy-controller.md) from one tower to a **wall of one to four adjacent piles, each one to four cubes high**. The full setup uses up to 16 cubes. Up to eight form the reference wall and eight, two per colour, lie loose. The heights may differ from pile to pile.

The controller also repairs its work. It straightens crooked cubes, closes wide gaps, and picks up fallen cubes to rebuild what is missing. The control logic is hand-written, with no trained model. It uses the masked phone view, the wrist view, the joint readings and the station calibration, never simulator cube poses.

For the physical SO-101, see [Wall in the home TA console](home-wall-ta.md).

## Run in simulation

Run from the repository root with `uv`, Python 3.12 and a working Vulkan driver. On macOS install MoltenVK once with `brew install molten-vk`. No robot, camera or checkpoint is needed.

```sh
uv sync --locked

# One random wall, filmed at 3x speed
uv run --locked python -m scripts.evaluate_home_wall --seed-start 3 --output output/home-wall/try.jsonl --video output/home-wall/try.mp4

# A cube is knocked off half-way
uv run --locked python -m scripts.evaluate_home_wall --heights 3-2-1 --disturb knock --output output/home-wall/try.jsonl --video output/home-wall/knock.mp4

# Your own wall
uv run --locked python -m scripts.evaluate_home_wall --build configs/home_copy_build.json --output output/home-wall/try.jsonl

# Tests
uv run --locked python -m unittest tests.test_home_wall_policy
```

| Option | Meaning |
|---|---|
| `--columns` | Number of piles, 1 to 4 (default: random, 2 to 4) |
| `--heights` | Height of each pile, such as `2-4-1` |
| `--build` | JSON file with the exact wall, piles from chair-left to chair-right, bottom first |
| `--disturb` | `nudge` shifts a standing cube 7–10 mm and turns it 12–20°, `knock` throws one off the wall. Happens once, at a random moment |
| `--seeds`, `--seed-start` | Number of scenes and the first seed |
| `--output` | Result file, one JSON line per episode. New runs are added to the end |
| `--video` | Films the first episode only |
| `--arm` | Simulated arm: `refined` (default), `pilot`, `physical` or `original` |
| `--calibration-error` | Shifts each joint zero by up to 0.5° and the phone camera by up to 2 mm |

## What counts as success

The colours and heights of every pile must match the reference, and the wall must rest for 0.5 s without being touched. It must also be tidy:

| | Limit |
|---|---|
| Gap between neighbouring cubes | 5 mm |
| Front-to-back step between neighbours | 6 mm |
| Cube off the one below | 6 mm |
| Cube turned | 10° |
| Reference moved | 10 mm |

## Results

Random walls of 2 to 4 piles that were not used during development, on the `refined` arm unless stated:

| Condition | Seeds | Correct and tidy walls |
|---|---|---|
| Undisturbed | 94000–94039 | **40/40** |
| One cube nudged crooked half-way | 94100–94139 | **40/40** |
| One cube knocked off half-way | 94200–94239 | **40/40** |
| `pilot` arm, undisturbed | 94400–94419 | 20/20 |
| Calibration errors, undisturbed | 94320–94339 | 17/20 |

An earlier version scored 102/120 on other fresh walls (seeds 93000–93239). Its failures led to the last fixes, so those seeds no longer count as unseen. A wall takes about two simulated minutes.

## How it works

1. **Read.** The wrist camera looks at the reference from a pose where the fingers hide nothing. Every possible wall is drawn into the picture and the best match is kept. Two views must agree.
2. **Build row by row.** Cubes for levels 1 to 3 are held front and back, so neighbours are not in the way. The vertical hand cannot reach level 4: those cubes are held at their sides by a tilted hand, which turns them square before letting go.
3. **Look after every move.** The phone view is explained by drawing all known cubes. This gives the place and angle of the top cube of every pile, notices missing cubes, and finds loose cubes even right beside the wall.
4. **Repair before going on.** A top cube that is more than 3.5 mm or 6° off, or leaves a gap of more than 3.5 mm at the standard pitch, is gripped again, lifted a few millimetres and set down in its place. Only places relative to the other piles matter: the wall as a whole may stand up to 5 mm off its mark.
5. **Fallen cubes** are ordinary loose cubes and are used again. If one blocks a place it is set aside first. If the hand is too wide for a low place beside a tall pile, the neighbour's top cube is taken off and rebuilt later.
6. **Two neighbouring piles of four.** The last cube is set down about 11 mm outwards, so a finger fits in between, and is then pushed in.

Hand paths are checked against all known cubes with the true shape of the gripper. Near cubes the hand waits for its joints, which trail their commands by up to 7°.

## Limits

- Only the top cube of a pile is judged and repaired. Cubes below it were checked when they were on top.
- A cube that lies cornerwise and tight against a pile of three or more may be out of reach.
- With calibration errors, some walls run out of time on repeated repairs, or the last of two piles of four fails.
- The benchmark scores above are for simulation. The [physical console](home-wall-ta.md) uses separate calibration and repair thresholds.

- [Controller](../src/so101/policy/scripted/home_wall.py) and [perception](../src/so101/policy/scripted/home_wall_vision.py)
- [Random walls, disturbances and success check](../src/so101/simulator/home_wall_task.py)
- [Evaluation script](../scripts/evaluate_home_wall.py)
