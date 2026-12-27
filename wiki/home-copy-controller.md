# Home Copy • camera-driven controller

This controller plays the [Home Copy simulator](home-copy-simulator.md) from start to finish. It reads the reference tower through the wrist camera, then rebuilds it at the copy spot from the loose cubes. It handles **single towers of up to six cubes**. The control logic is hand-written, with no trained model. It uses the masked phone view, the wrist view, the joint readings and the station calibration, never simulator cube poses.

## Run it

Run from the repository root with `uv`, Python 3.12 and a working Vulkan driver. On macOS install MoltenVK once with `brew install molten-vk`. No robot, camera or checkpoint is needed.

```sh
git fetch origin
git switch luca/home-copy
uv sync --locked

# One four-cube episode, filmed at 3x speed
uv run --locked python -m scripts.evaluate_home_copy --levels 4 --seed-start 70000 --output output/home-copy-policy/try.jsonl --video output/home-copy-policy/try.mp4
```

This scene should end with `70000 4 success` and a step count. Open `output/home-copy-policy/try.mp4` to watch it.

```sh
# Ten six-cube scenes
uv run --locked python -m scripts.evaluate_home_copy --levels 6 --seeds 10 --output output/home-copy-policy/six.jsonl

# The same scenes with small calibration errors
uv run --locked python -m scripts.evaluate_home_copy --levels 6 --seeds 10 --calibration-error --output output/home-copy-policy/six-off.jsonl

# Tests
uv run --locked python -m unittest tests.test_home_copy_policy
```

| Option | Meaning |
|---|---|
| `--levels` | Tower height, 1 to 6 |
| `--seeds`, `--seed-start` | Number of scenes and the first seed |
| `--output` | Result file, one JSON line per episode. New runs are added to the end |
| `--video` | Films the first episode only |
| `--calibration-error` | Shifts each joint zero by up to 0.5° and the phone camera by up to 2 mm |

In the result file, `success` and `reason` give the outcome, `target` and `read` the true and perceived tower, `stack` the final build, and `log` the controller's last decisions. An episode has 30 steps per simulated second.

## Use it from code

```python
from so101.policy.scripted.home_copy import HomeCopyPolicy, home_kinematics
from so101.simulator.home_copy_task import HomeCopyTask

task = HomeCopyTask(seed=0, levels=4)
policy = HomeCopyPolicy(home_kinematics(task.sim))
observation = task.observe()
while task.reason is None and not policy.done:
    observation, info = task.step(policy.act(observation))
```

`act` returns six absolute follower values for the next 1/30 s: five joint angles in degrees and the jaw opening in percent. This short loop stops as soon as the controller finishes. The evaluation script waits up to two more seconds for the tower to settle and be scored.

- [Controller](../src/so101/policy/scripted/home_copy.py) and [cube and tower perception](../src/so101/policy/scripted/home_vision.py)
- [Random scenes and success check](../src/so101/simulator/home_copy_task.py)
- [Evaluation script](../scripts/evaluate_home_copy.py)

## How an episode is scored

The simulator defines no scoring, so these rules are ours. Cubes start up to 4 mm and 8° off their marks and the reference up to 2 mm off. Success needs the exact color order at the copy spot, the first cube within 20 mm and the others within 12 mm of center, all released and still for 0.5 s, with the reference moved by no more than 10 mm. The time limit is 12 s plus 24 s per cube.

## Results

Code was frozen before these runs. The seeds start at 70000 and were not used for tuning.

| | 4 cubes | 6 cubes |
|---|---:|---:|
| Exact calibration | 38/40 | 37/40 |
| Small calibration errors | 19/20 | 17/20 |
| Median simulated time, exact calibration | 57 s | 103 s |

Of the five failures with exact calibration, three stopped because no loose cube of the needed color was in view, and two finished a tower that did not pass the check. Of the four with calibration errors, two could not read the reference and two ran out of time.

## Limits

- Tested in simulation only. Connecting it to the real arm and cameras is still to do.
- Side-by-side columns are not supported.
- The simulator [does not validate precision stacking](home-copy-simulator.md#replay-validation). Its mean endpoint error against the real arm is 4.27 mm. Start with a two-cube tower on hardware.
