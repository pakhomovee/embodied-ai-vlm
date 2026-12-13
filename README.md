# SO-101 manipulation

Start with the [project wiki](wiki/README.md) for the simulation specification, policy architecture, and course references.

See the [behaviour cloning study](wiki/training/bc-study.md) and [measured results](wiki/training/bc-results.md). For GPU training, follow the [LeRobot v3 download and BC runbook](wiki/training/runbook.md).

Use the [results dashboard](wiki/training/progress.md) to compare experiments and download charts. The GPU launcher saves a shareable `runs/bc-v3/results.zip` with offline HTML, CSV tables and JSON.

To operate the simulated arm or record a demonstration, see the [Lift](wiki/simulation/tasks/lift.md#run-or-record-an-episode), [Stack](wiki/simulation/tasks/stack.md), and [Sort](wiki/simulation/tasks/sort.md) recording guides.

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
