# Track 1 simulator policy interface

Set `POLICY`, `TASK` (lift, stack or sort), `NORMALIZED`, `STATION` and `SEED` in [run.py](run.py).
The included [dummy_eval.py](dummy_eval.py) holds the measured pose. Install your policy's dependencies in the simulator environment.

Run from the repository root with GPU access.

```sh
.venv/bin/python simulator-ta-interface/run.py
```

The runner uses the [TA console](guidance/track1_details/robot_console2/scripts/robot_console.py) policy adapter, prompts, home checks and target limits. Select the same Python file and unit mode in the real console. Normalized mode uses the simulated station's encoder spans and the real console uses the connected followers' calibration.

The interactive 3D window shows the whole station. Right-drag to look around, use WASD to move and scroll to zoom. Hold Shift for finer control. Close the 3D window to stop. Set `SHOW_3D = False` to disable it.

The separate preview shows the policy camera feeds side by side. Press Q or Esc there to stop. Set `SHOW_WINDOW = False` to hide the preview. The policy still needs GPU rendering.

Each episode runs for up to 45 simulated seconds at 30 Hz and prints the termination reason and step count. Simulation time excludes inference latency. Physical task success depends on camera alignment, calibration, timing and contact dynamics.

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

All 233 copied files matched their sources byte for byte. All three tasks loaded with local imports, configurations and robot model paths.

The example reproduced home targets for all three tasks in both unit modes with synthetic observations. All three tasks ran for three physics control steps with the preview enabled and synthetic frames. The test session could not reach the macOS Metal compiler service to render live frames.
