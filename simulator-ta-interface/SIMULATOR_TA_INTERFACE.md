# Track 1 simulator policy interface

Run from the repository root with desktop access, Tk, and a SAPIEN-compatible GPU.

```sh
uv sync --locked --inexact
uv pip install -r simulator-ta-interface/scripted_policy/requirements.txt
.venv/bin/python simulator-ta-interface/run.py
```

The original [TA console](guidance/track1_details/robot_console2/scripts/robot_console.py) opens alongside the SAPIEN viewer. Lift loads initially. Choose Lift, Stack or Sort to load a scene. The camera tiles and policy inputs use the same simulated observations.

1. Use [scripted_policy_eval.py](scripted_policy/scripted_policy_eval.py) with Normalized checked by default. It reads the selected task from the console prompt. For a pose hold, apply [dummy_eval.py](dummy_eval.py).
2. Choose the same normalized or degree mode as on the robot. Normalized mode uses the station encoder spans.
3. Click **Check readiness**, then **Run policy**. Readiness checks the starting pose and tests inference without moving the arms.
4. Press **Esc** in the console or **Emergency stop** to stop. Closing the viewer also latches stop. Click **Reset stop** to unlock the controls, then **Reset** to start a new random episode. The terminal prints the seed for each episode. Manual torque release is disabled.

Set the initial policy, units, station and optional 3D viewer in [run.py](run.py). The viewer renders on each GUI pump. The terminal reports policy, simulator step, viewer or console redraw times above 250 ms. Set `SHOW_3D = False` to skip preview rendering entirely. The viewer supports right-drag, WASD and scroll. Physics advances on policy commands for up to 45 simulated seconds at 30 Hz. Slow rendering or inference extends wall time. The console reports the termination reason and step count.

## Replacing the copied dependencies

Each path below is both the source relative to the repository root and the destination relative to `simulator-ta-interface/`. The tracked sources came from `3e69244`. The console scripts came from the local, untracked guidance folder.

| Original path | Purpose |
| --- | --- |
| `src/so101/simulator/` | Task environments, physics and rendering |
| `src/so101/actuator/` | Joint drives and calibration |
| `src/so101/__init__.py` and `src/so101/config.py` | Package initialization and configuration loader |
| `configs/` | Hydra task and station settings |
| `assets/` | Scene meshes and textures |
| `guidance/track1_details/track1_reference_scripts/assets/SO101/` | Robot URDF and meshes |
| `guidance/track1_details/robot_console2/scripts/` | TA console, policy adapter and unit conversions |

Replace each destination with a fresh copy at the same relative path. Keep corresponding simulator code, settings and assets together. Only generated Python caches and macOS metadata were excluded. The interface logic lives in [run.py](run.py).

## Verification

The console worker and main-thread command queue passed reset, readiness, three policy steps and emergency stop for all three tasks in both unit modes using synthetic observations and stubbed physics. The macOS test session could not initialize the Tk display or SAPIEN renderer. Live feeds and window interaction remain unverified.

The simulator appends console events to `simulator-ta-interface/outputs/console.jsonl`. Search for `operation_error` to find failed runs and joint tracking errors.
