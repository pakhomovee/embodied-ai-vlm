# Track 1 simulator policy interface

Set `POLICY`, `TASK` (lift, stack or sort), `NORMALIZED`, `STATION` and `SEED` in [run.py](run.py).
The included [dummy_eval.py](dummy_eval.py) holds the measured pose. Install your policy's dependencies in the simulator environment.

Run from the repository root with GPU access.

```sh
.venv/bin/python simulator-ta-interface/run.py
```

The runner uses the [TA console](../guidance/track1_details/robot_console2/README.md) policy adapter, prompts, home checks and target limits. Select the same Python file and unit mode in the real console. Normalized mode uses the simulated station's encoder spans and the real console uses the connected followers' calibration.

Each episode runs for up to 45 simulated seconds at 30 Hz and prints the termination reason and step count. Simulation time excludes inference latency. Physical task success depends on camera alignment, calibration, timing and contact dynamics.

## Verification

The example reproduced home targets for all three tasks in both unit modes with synthetic observations. The rendered test stalled during macOS GLFW window creation before the first frame.
