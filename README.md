# SO-101 manipulation

Start with the [project wiki](wiki/README.md) for the simulation specification, policy architecture, and course references.

The [experiment register](experiments/README.md) covers the BC and PPO runs, measured results, demonstration provenance and real-data compatibility. See the [behaviour cloning study](wiki/training/bc-study.md) for the design and the [LeRobot v3 download and BC runbook](wiki/training/runbook.md) for GPU commands.

Use the [results dashboard](wiki/training/progress.md) to compare experiments and download charts. The GPU launcher saves a shareable `runs/bc-v3/results.zip` with offline HTML, CSV tables and JSON.

Run the [mixed simulation and real BC study](experiments/mixed-bc-plan.md) with `bash scripts/run_mixed_bc_vm.sh` on the [GPU VM](wiki/training/runbook.md#mixed-data-and-measured-pose-study). It compares three data mixtures before testing arm targets relative to the measured pose. The separate study archive is `runs/bc-mixed-v1/results.zip`.

To operate the simulated arm or record a demonstration, see the [Lift](wiki/simulation/tasks/lift.md#run-or-record-an-episode), [Stack](wiki/simulation/tasks/stack.md), and [Sort](wiki/simulation/tasks/sort.md) recording guides.

## Fly around the TA simulator

After the [graphics setup](#simulation-smoke-test), open the calibrated two-arm scene from the repository root.

```sh
uv run --locked python -m scripts.view_ta --task sort
```

Use **WASD** to move, **Q/E** to descend or rise and drag to look around. Press **R** to recenter or **Esc** to exit. Choose `--task lift` or `--task stack` for the single-arm scenes. The [viewer guide](wiki/simulation/interactive-review.md) also covers playback of individual demonstrations.

The [verified TA profile](wiki/simulation/ta-refined.md) passed 50/50 Lift, 85/100 Stack and 77/100 Sort demonstration replays. The viewer selects `ta_refined`. Existing experiments keep the `track1` default. See [the baseline](wiki/simulation/ta-fixed.md) for `ta_fixed` and the [evaluation rules](wiki/evaluation/README.md) for the distinction between demonstration replay and policy evaluation.

For interactive quality review, open the [path-traced Lift viewer](wiki/simulation/interactive-review.md).

## Simulation smoke test

On macOS, install MoltenVK once. The simulator discovers its driver manifest in the standard Homebrew prefix or the directory given by `HOMEBREW_PREFIX`.

```sh
brew install molten-vk
```

From the repository root, run the tests:

```sh
uv run --locked python -m unittest discover -s tests -v
```

`uv` sets up the Python 3.12 environment from `uv.lock`. The test loads the bundled SO-101 model, steps physics, and captures a 640 × 480 wrist-camera frame using SAPIEN's offscreen renderer.
