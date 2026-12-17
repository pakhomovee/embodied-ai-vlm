# Sort ten-run evaluation

Run on 2026-12-17 with the policy in `final/`, default calibration, automatic grasp selection, and red assigned to the right zone. Sort used randomized seeds 0–9. Each trial ran in a fresh process with the preview disabled and a four-minute timeout.

The macOS terminal could not reach the Metal shader compiler. This run used Chrome’s bundled SwiftShader CPU Vulkan driver with a local compatibility shim for SAPIEN’s macOS portability-extension request. The policy still consumed rendered front and wrist images.

Reproduce from the repository root using the same local renderer setup.

```sh
uv run --locked --project final python /private/tmp/final_sort_ten_runs.py
```

Lift smoke test, seed 2: **Pass** in 7.0 s. Simulator reported success. [Lift log](/private/tmp/final-sort-ten-5akfxpgo/lift-2.log)

**0 passed out of 5 completed trials** (5/10 recorded).

| Seed | Outcome | Seconds | Detail | Log |
| --- | --- | ---: | --- | --- |
| 0 | Error | 11.2 | RuntimeError: Placement stalled. waypoint 2 error [ 1.1 -2.4 -5.4  0.3  0.5] deg, tip [0.27  0.497 0.097] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-0.log) |
| 1 | Error | 10.8 | RuntimeError: Placement stalled. waypoint 2 error [ 1.  -2.4 -5.4  0.3  0.4] deg, tip [0.27  0.498 0.097] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-1.log) |
| 2 | Error | 10.9 | RuntimeError: Placement stalled. waypoint 2 error [ 1.2 -2.5 -5.4  0.6  0.5] deg, tip [0.269 0.497 0.097] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-2.log) |
| 3 | Error | 9.4 | RuntimeError: Placement stalled. waypoint 5 error [ 1.2  0.1 -1.9 -0.   0.7] deg, tip [0.266 0.497 0.033] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-3.log) |
| 4 | Error | 10.8 | RuntimeError: Placement stalled. waypoint 1 error [ 0.4  0.4 -0.5  1.9  1. ] deg, tip [0.254 0.49  0.077] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-4.log) |
