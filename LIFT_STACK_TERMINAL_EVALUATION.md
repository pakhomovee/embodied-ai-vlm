# Lift and Stack terminal evaluation

Run on 2026-12-17 using the simulator's default calibration and automatic grasp selection. Both tasks used randomized seeds 0–9, including Lift's default seed 2. Stack also used its default seed 75. Each trial ran in a fresh process with the preview disabled and a 240-second timeout.

The macOS runner initializes AppKit and uses Chrome's bundled SwiftShader CPU Vulkan driver to render the front and wrist camera images. The runner builds the SAPIEN portability-extension shim in a temporary directory. It requires Google Chrome in `/Applications` and `clang` via the Xcode Command Line Tools.

Run from the repository root.

```sh
uv run --locked --project final python final/evaluate_lift_stack.py
```

The runner writes timings, outcomes, simulator metrics, and tracebacks to [lift_stack_terminal_results.csv](lift_stack_terminal_results.csv). A pass requires the simulator to report task success.

## Results

| Task | Seeds | Passed | Policy errors |
| --- | --- | ---: | ---: |
| Lift | 0–9 | 10/10 | 0 |
| Stack | 0–9 | 8/10 | 2 |
| Stack reference | 75 | 1/1 | 0 |

Stack seeds 4 and 9 stalled during placement. Both default seeds passed. All 21 trials initialized the SwiftShader renderer and finished within the timeout.
