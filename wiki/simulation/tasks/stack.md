# Stack

Explore the calibrated scene with `uv run --locked python -m scripts.view_ta --task stack`. The [TA regression](../ta-refined.md#stack) passes 85/100 replays under the support and dwell rule. [Replay episode 38](../interactive-review.md#fly-during-a-demonstration) to inspect an off-center success.

Use the right arm to pick up the red cube, place it centrally on the green cube, and withdraw the jaws. Both 3 cm cubes are dynamic. Pushing green changes where red must be placed. The prompt and six starting joint targets come from the course console. [Course task definitions](../../../guidance/track1_robot_console/scripts/robot_console.py)

## Operate and record

Start a keyboard and mouse trial from the repository root.

```sh
uv run --locked python scripts/record_stack.py --seed 3
```

For a calibrated SO-101 leader, use its port and its own calibration file.

```sh
uv run --locked --extra leader python scripts/record_stack.py --input leader \
  --port /path/to/leader-port --calibration /path/to/calibration.json --seed 3
```

**Space** starts or pauses time. The large third-person view and jaw close-up help with grasp and release. The display reports red-on-green support, horizontal center offset in mm, release and consecutive stable physics ticks. Leader input loss pauses the current episode. Use **N** to save an unfinished trial as aborted and advance, **Enter** after a result, or **Esc** to save and finish. Add `--episodes N` to collect consecutive seeds. [Shared operator controls](lift.md#run-or-record-an-episode)

## Reset and scoring

The course preset samples B/1 or G/6 for red, and C/2, J/9, X/7 or Y/8 for green. For each cube, it draws a resting face and yaw, then fits the rotated footprint inside the clear right zone. Both placements are resampled together if they violate the 5 mm clearance. The simulator checks the settled cubes for table contact, separation, containment and low velocity. The augmented preset also varies each cube's paint shade, markings and finish. Append `reset_profile=augmented` to a recording command. [Stack configuration](../../../configs/stack_env.yaml)

A right-arm opposing-jaw grasp of red must occur during the episode. Green must rest on the table and support red on its upper face. Red’s center must be above green’s. Both cubes must clear the followers and stay at or below 0.01 m/s linear speed and 0.2 rad/s angular speed. These conditions must hold together for 0.5 s, or 120 consecutive ticks at 240 Hz. A broken condition resets the timer. As in [Stanley’s Stack scorer](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/stack_env.py#L49-L68), horizontal offset and the 5 mm `centered` flag are diagnostics only. A fall by either cube ends the episode. The benchmark horizon is 390 actions at 30 Hz. Manual recordings default to 1,800 actions and store the configured horizon. [Stack environment](../../../src/so101/simulator/stack_env.py)

The pickup tracker requires an opposing-jaw grasp with at least 2 cm of red underside clearance for 120 consecutive ticks at 240 Hz. It measures horizontal green displacement from the collision center. Stack and Sort both block release on touching or penetrating arm contacts and on force-bearing contacts even with a small positive gap.

The [curated LeRobot v3 Stack release](../../data/README.md#how-the-replays-were-produced) has one verified demonstration per operator seed. All 50 timed placements satisfy the full physical predicate within 390 actions, including 11 with controller-generated continuations. The unrestricted variant shares those parents. Keep it separate for comparisons. Score learned policies independently on fresh resets. [Training protocol](../../training/runbook.md)

## Reference and replay

```sh
uv run --locked python scripts/record_stack.py --input reference
uv run --locked python scripts/record_stack.py --replay /path/to/saved/stack-episode
```

The fixed seed-3 reference physically picks, carries and releases red through the same six-joint-target interface as an operator. Its saved episode goes under `dataset/sim/stack/` with synchronized front and right-wrist RGB, joint states, applied targets and the final observation. The reset manifest identifies both specimens and their sampled and settled poses. Step records include both cube trajectories, grasp history, support, velocities, centering and dwell. Replay checks both trajectories and the terminal result. [Reference targets](../../../configs/stack_reference.yaml)

### Cross-platform reference check

The original seed-3 script at `8d2bb23` settled 6.14 mm off center in a local Linux x86-64 replay with SAPIEN 3.0.3. Red stayed supported and released through step 390, but the historical 5 mm limit prevented dwell from starting. The revised waypoints seat the jaws 5 mm deeper, adjust shoulder pan by 0.1° at grasp and compensate for the carried cube's offset at release.

| Local simulator | Original offset | Revised offset | Step reaching 120 ticks with revised targets |
|---|---:|---:|---:|
| Linux x86-64 under emulation | 6.14 mm | 3.06 mm | 233 |
| macOS on Apple silicon | 0.99 mm | 1.31 mm | 235 |

For a sensitivity check, vary shoulder pan at the descent and closure waypoints together by 0, ±0.0001°, ±0.001°, ±0.01° and ±0.05°. All nine revised cases passed on each platform with image rendering disabled. These runs exercise one scripted reset. They do not measure learned policy performance. The training release, simulator and task thresholds are unchanged.
