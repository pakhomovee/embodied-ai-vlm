# Phase 3b learned motor response

For new TA console integrations see the [physical drive](physical-drive.md) and [π0.5 interface guide](ta-policy-interface.md).

Use `so101.simulator.motor_response.SimDriver` to test a policy with the TA follower's estimated delay and tracking error. This is an optional simulator mode. Calling `env.step` still runs the original position drive.

For the improved command replay and the paired trajectory benchmark, see [calibrated tracking](motor-tracking.md). This page describes the original `response` profile.

## Try a recording

Follow the [graphics setup](../../README.md#simulation-smoke-test) first. SAPIEN initializes its renderer even when replay skips image capture. With the [TA archive](../training/runbook.md) under `dataset/lerobot-v3/real`, run from the repository root.

```sh
uv run --locked --extra policy --extra lerobot-data python -m scripts.replay_motor_response --task lift --episode 13
```

The script uses `station_8490` with the [Phase 3b wrist fit](wrist-lens.md). It places the cubes and robot at the recorded start, then sends the recorded actions through the learned drive. The measured trajectory after the first frame is discarded. The replay stops at a terminal event or the last recording interval. Stack episode 12 and Sort episode 17 are additional held-out examples.

To check the model, timing and all three tasks without recordings, run

```sh
uv run --locked --extra policy python -m unittest discover -s tests -p test_motor_response.py -v
```

## Use a policy

Create a fresh driver after reset and any initial placement. Use it for every step of the episode. From the repository root, a single control step looks like this.

```python
import numpy as np
from scripts.replay_ta_fixed import replay_env
from so101.simulator.motor_response import SimDriver

env = replay_env("lift", None, "station_8490", wrist_fit=True)
try:
    obs, _ = env.reset(seed=42)
    driver = SimDriver(env)
    target = np.concatenate(list(obs["state"].values()))  # hold the starting pose
    obs, reward, terminated, truncated, info = driver.step(target)
finally:
    env.close()
```

Pass a flat absolute position target with five angles in **degrees** and a jaw opening in **percent** per arm. Lift and Stack use the right arm. Sort uses left then right. Convert normalized TA commands once with `so101.actuator.ta.demo_degrees(command, env.station.arm)`. The observation, termination and tick callback follow the environment API. The `applied_action` field reports the predicted arm targets and clipped jaw commands.

## Calibration and scope

The bundled `motor_response.npz` contains two GRUs fitted on the 200 real demonstrations in the project's π0.5 training split. The 24 validation, 24 test and two stationary episodes were excluded. This is the training-split fit (fold 0) for online simulation. A full out-of-fold archive evaluation requires other fits.

At 30 Hz the model starts from the initial joint readings and uses only past and current position requests. It averages two learned corrections to a target delayed by three commands. The five arm joints follow the resulting trajectory over eight 240 Hz physics ticks. The current jaw command drives the original SAPIEN gripper directly. SAPIEN computes contact, object motion and task outcomes.

The networks run on the CPU and require the `policy` extra. Use synchronous observations. The fit has limited coverage of collisions, unusual poses and recovery motions. It is for simulation only and provides no hardware control or guarantee of real-robot success.
