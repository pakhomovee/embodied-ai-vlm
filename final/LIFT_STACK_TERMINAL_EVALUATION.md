# Lift and Stack terminal evaluation

Run on 2026-12-17 using the simulator's default calibration and automatic grasp selection. Both tasks used randomized seeds 0–9, including Lift's default seed 2. Stack also used its default seed 75. Each trial ran in a fresh process with the preview disabled and a 240-second timeout.

The macOS runner initializes AppKit and uses Chrome's bundled SwiftShader CPU Vulkan driver to render the front and wrist camera images. The runner builds the SAPIEN portability-extension shim in a temporary directory. It requires Google Chrome in `/Applications` and `clang` via the Xcode Command Line Tools.

Run from the repository root.

```sh
uv run --locked --project final python final/evaluate_lift_stack.py
```

The runner writes timings, outcomes, simulator metrics, and tracebacks to [lift_stack_terminal_results.csv](lift_stack_terminal_results.csv). A pass requires the simulator to report task success.
