# TA simulator calibration

This page documents the baseline. For the verified 50/50 Lift, 85/100 Stack and 77/100 Sort run, select [`setup=ta_refined`](ta-refined.md). [Fly around the scene](interactive-review.md) without a dataset.

Select [`setup=ta_fixed`](../../configs/setup/ta_fixed.yaml) for Lift, Lift Hold, Stack or Sort. The default `track1` preserves previous experiments. The intermediate `ta` profile reproduces the earlier unit, jaw and fingertip calibration.

## Try it

From the project root, render a seeded Lift scene or start the keyboard simulator.

```sh
uv run --locked python -m scripts.render_lift --output runs/ta-fixed setup=ta_fixed
uv run --locked python -m scripts.record_lift --input keyboard setup=ta_fixed
```

In Python, pass the profile when composing the environment.

```python
from so101.config import compose_run
from so101.simulator.sort_env import SortEnv

env = SortEnv(compose_run("sort_env", ["setup=ta_fixed"]))
try:
    observation, info = env.reset(seed=17)
    print(observation["state"], observation["images"].keys())
finally:
    env.close()
```

Lift and Stack share the fitted overhead pose. Sort defaults to the later framing. Add `setup.front_view=sort_A` for the view used before episode 49. Both wrists have independent focal lengths and aim. The simulator and the geometric projection helpers use the same calibration.

## Coordinate conventions

The simulator accepts five follower angles in degrees and one jaw percentage per arm. Sort uses left then right. For normalized TA recordings, use [`demo_degrees`](../../src/so101/actuator/ta.py) once. Pass degree-valued actions directly. The drive adds the joint offsets when writing model angles and subtracts them on readback. The model still clamps requests at the URDF stops. A 0% jaw request can therefore produce an applied value near 18.4% on the right or 14.3% on the left.

The previously assumed joint zeros put the modeled right fingertips below the table at closure. Matching finger corners alone also left the cube far from its observed position in the wrist view. The revised fit uses first-frame top-view cube locations, pre-contact wrist silhouettes, finger landmarks and jaw closure poses. It translates both bases, adjusts joint zeros, and puts the virtual lenses near the modeled carrier. The numbers describe an effective mapping for this archive. The recordings do not uniquely identify mechanical zero, mounting position and optical scale. Keep these corrections in simulation.

## Reproduce the comparison

The [verification script](../../scripts/replay_ta_fixed.py) reads the original TA LeRobot v3 Parquet files under `dataset/lerobot-v3/real/{lift,stack,sort}/data`. The [fixtures](../../experiments/records/ta-fixed-replays.csv) store the original estimated cube placements and the expected success flag from the offline calibration trial. The current Stack check uses the [physical placement rule](tasks/stack.md), with 5 mm retained for diagnostics. The trial used the previous top-view centroid projected at 15 mm height and an image-based yaw estimate. It kept the cube placements and scoring criteria identical between variants.

```sh
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --suite
```

The first command checks Lift 0, Stack 13, Sort 43 and Sort 68. The suite checks all 52 baseline outcomes. The current scores are 11/11 Lift, 14/21 Stack and 14/20 Sort. Stack 13 is the additional example outside the 20-episode Stack sample. A passing regression check means that recorded misses also match the experiment.

| Demonstration sample | Previous TA profile | Fixed profile |
|---|---:|---:|
| Lift 0 and every fifth episode from 3 to 48 | 0/11 | 11/11 |
| Sort every fifth episode from 3 to 98, historical carry requirement | 0/20 | 13/20 |
| Sort, same episodes under physical placement scoring | — | 14/20 |
| Stack every fifth episode from 0 to 95, original 5 mm rule | 0/20 | 2/20 |
| Stack, same episodes under physical placement scoring | — | 13/20 |

The replay uses measured follower positions and finite differences for five joints, recorded gripper requests and the ordinary SAPIEN contacts. It scores the task condition every physics tick. Stack 13 also passes the physical placement rule at a 7.61 mm offset. The original model and the corrected model use the same friction, table, task thresholds and recorded movements. In Stack, 18 of 20 recordings ended with red supported by green, but most placements missed the historical 5 mm centering threshold. The physical rule requires a prior grasp, full release, support and 120 consecutive stable ticks. Lift 0 is sensitive to rounding of the position path before velocity calculation. The replay uses SAPIEN's native joint-position precision.

These are demonstration replays. They provide no closed-loop MT-06 success estimate or hardware validation.
