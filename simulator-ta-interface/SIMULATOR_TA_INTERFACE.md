# Track 1 simulator policy interface

This folder connects the TA console’s policy interface to the simulator so we can test our final submission before running it on the robot. It uses the same policy adapter as the TA console, so we can load the same Python file and test it with simulated camera images and joint readings. The observation and action formats match the console exactly.

One difference matters for Lift. The simulator supplies calibration scales for all three tasks, while the current TA console supplies them only for Stack and Sort. See [Policy inputs and outputs](#policy-inputs-and-outputs) for details.

## Available policies

| Policy | Entry script | Status |
| --- | --- | --- |
| Scripted policy (default) | [scripted_policy/scripted_policy_eval.py](scripted_policy/scripted_policy_eval.py) | only lift works |

## Run a policy

Run all commands from the repository root. You need a desktop session, Tk, `uv` and a SAPIEN-compatible GPU.

Install the project and the scripted policy dependencies once.

```sh
uv sync --locked --inexact
uv pip install -r simulator-ta-interface/scripted_policy/requirements.txt
```

Launch the simulator.

```sh
.venv/bin/python simulator-ta-interface/run.py
```

1. The console opens with **Lift** and the scripted policy selected. To switch policies, paste the entry script’s absolute path into **Policy file** and click **Apply file**.
2. Select **Lift**, **Stack** or **Sort**. Leave **Normalized** checked unless your policy expects degrees. (see ta comment guidance/track1_details/robot_console2/README.md)
3. Click **Check readiness**. This checks the starting pose and requests one action without moving the arms.
4. Click **Run policy**. The console reports the termination reason and step count. Click **Reset** for a new random episode. The terminal prints its seed.

Press **Esc** or click **Emergency stop** to stop. Closing the viewer also stops the simulation. Click **Reset stop**, then **Reset** to start again.

## Add your own policy

Start with the [pose-hold template](dummy_eval.py). Replace `my_policy` with your policy name.

```sh
mkdir -p simulator-ta-interface/my_policy
cp -n simulator-ta-interface/dummy_eval.py simulator-ta-interface/my_policy/my_policy_eval.py
realpath simulator-ta-interface/my_policy/my_policy_eval.py
```

1. Keep the exported names `DummyPolicyConfig` and `DummyPolicy`. Replace the body of `get_actions(self, observation)` with your inference code. The console also accepts `get_action`. It creates a fresh policy for each check and run and calls `reset()` if defined.
2. Keep model files and helpers in your policy folder. Resolve paths relative to `Path(__file__).resolve().parent`. For package imports, see [the scripted entry point](scripted_policy/scripted_policy_eval.py).
3. If your policy needs extra packages, list them in `simulator-ta-interface/my_policy/requirements.txt` and run `uv pip install -r simulator-ta-interface/my_policy/requirements.txt`.
4. Launch the simulator as above. Paste the path printed by `realpath` into **Policy file**, click **Apply file**, then check readiness and run. Add your script and task status to the table above.

### Policy inputs and outputs

Use `observation["prompt"]` to distinguish Lift from Stack. Both use the same policy type.

| Task | `config.policy_type` | Keys in `observation["images"]` | Keys in `observation["state"]` in output order |
| --- | --- | --- | --- |
| Lift, Stack | `single_arm` | `front`, `wrist` | `right_arm` |
| Sort | `dual_arm` | `front`, `left_wrist`, `right_wrist` | `left_arm`, then `right_arm` |

Images are RGB `uint8` arrays of shape `(480, 640, 3)`. Each arm has six values in order — shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper opening. The first five values use normalized units from −100 to 100 by default, or degrees with **Normalized** unchecked. The gripper always uses 0–100%.

**Calibration scales.** In normalized mode, the [current TA console](../guidance/track1_details/robot_console2/scripts/robot_console.py) passes calibration scales to the policy through `set_normalized_scales()` for Stack and Sort only. It skips this step for Lift. The simulator supplies scales for all three tasks. Leave **Normalized** checked for scripted Lift. For each arm the scripted policy first uses console-provided scales, then tries the saved LeRobot calibration for the ID in the active console log. If unavailable, it uses the TA recording’s reference spans, which may differ from the evaluation robot. The terminal reports which fallback was used.

Return **absolute targets** in the same units as the input. Return one vector of shape `(6,)` or `(12,)`, or a sequence of shape `(H, 6)` or `(H, 12)`. The console executes all H targets before asking for another prediction.

## Settings and logs

The simulator appends console events to `simulator-ta-interface/outputs/console.jsonl`. Search for `operation_error` to find failed runs and joint tracking errors.

Set the initial policy, units, station and optional 3D viewer in [run.py](run.py). The viewer renders on each GUI pump. The terminal reports policy, simulator step, viewer or console redraw times above 250 ms. Set `SHOW_3D = False` to skip preview rendering entirely. The viewer supports right-drag, WASD and scroll. Physics advances on policy commands for up to 45 simulated seconds at 30 Hz. Slow rendering or inference extends wall time. The console reports the termination reason and step count.

## Replacing the copied dependencies

Each path below is both the source relative to the repository root and the destination relative to `simulator-ta-interface/`.

| Original path | Source commit | Purpose |
| --- | --- | --- |
| `src/so101/simulator/` | `3e69244` | Task environments, physics and rendering |
| `src/so101/actuator/` | `3e69244` | Joint drives and calibration |
| `src/so101/__init__.py` and `src/so101/config.py` | `3e69244` | Package initialization and configuration loader |
| `configs/` | `3e69244` | Hydra task and station settings |
| `assets/` | `3e69244` | Scene meshes and textures |
| `guidance/track1_details/track1_reference_scripts/assets/SO101/` | `3e69244` | Robot URDF and meshes |
| `guidance/track1_details/robot_console2/scripts/` | `6618852` (first tracked) | TA console, policy adapter and unit conversions |

The console scripts were untracked when copied. Both copies are identical in `6618852`. Commit `2d43bd0` later modified the simulator copy of `station.py`.

Replace each destination with a fresh copy at the same relative path. Keep corresponding simulator code, settings and assets together. Only generated Python caches and macOS metadata were excluded. The interface logic lives in [run.py](run.py).

## Verification

The console worker and main-thread command queue passed reset, readiness, three policy steps and emergency stop for all three tasks in both unit modes using synthetic observations and stubbed physics. The macOS test session could not initialize the Tk display or SAPIEN renderer. Live feeds and window interaction remain unverified.
