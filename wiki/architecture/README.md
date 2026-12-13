# Project layout

The simulator supports collection and replay for Lift, Stack and Sort. The training path reads simulated LeRobot v3 demonstrations for Lift and Stack, fits separate action-chunk BC actors and scores them on fresh simulator resets. PPO trains residual corrections on frozen chunks or fine-tunes a single-command model. The evaluator exercises the same actor and command adapter used by the console. The dashboard reads run artifacts. [GPU training runbook](../training/runbook.md) · [Simulation specification](../simulation/README.md)

## Repository tree

```text
README.md
wiki/                         # Project notes and decisions
guidance/                     # Original course materials, assets, and console
.python-version
pyproject.toml
uv.lock
tests/                        # Tests exercise the installed package
src/so101/
    simulator/
    actuator/
    policy/
    trainer/
    data/
    evaluation/
    visualization/            # Read run artifacts and render training progress
    utils/
        device.py             # PyTorch device selection
        s3.py                 # Verified, retryable release downloads
scripts/
    record_lift.py, record_stack.py, record_sort.py
    export_lerobot_dataset.py, extend_lift_demos.py
    download_dataset.py, download_sim_demos.py
    build_bc_release.py, run_chunk_bc.sh
    train_bc.py, train_ppo.py
    evaluate_policy.py
    dummy_eval.py              # Course console entry point
    plot_training.py           # Render a snapshot or launch the local viewer
configs/                      # Versioned experiment settings
dataset/
    reference/<task>/         # Optional course inputs for new exports
    sim/<task>/               # Temporary recorder output before export
    lerobot-v3/               # Original per-task real and sim collections
    lerobot-v3-bc-v1/         # Verified LeRobot v3 simulation collections for BC
runs/                         # Checkpoints, metrics, and rollout videos
```

## Component responsibilities

| Path | Responsibility |
|---|---|
| `src/so101/simulator/` | Own the SAPIEN scene, cameras, task resets, physics stepping, and success predicates. |
| `src/so101/actuator/` | Define joint order, normalize demonstration labels, limit target changes and translate console units into simulator drive targets. |
| `src/so101/policy/` | Preprocess RGB and joint history, predict single-arm targets and load portable actor checkpoints. |
| `src/so101/trainer/` | Fit chunks by masked L1 or a single action by likelihood, collect PPO rollouts and save the run configuration and checkpoints. |
| `src/so101/data/` | Record episodes, export LeRobot v3, filter eligible demonstrations and split BC data by reset seed. |
| `src/so101/evaluation/` | Run seeded rollouts and record binary outcomes, uncertainty and physical diagnostics per task. |
| `src/so101/visualization/` | Read run artifacts and render the progress dashboard. [Dashboard design](../training/progress.md) |
| `src/so101/utils/` | Share device selection and S3 downloads across entry points. `pick_device()` prefers CUDA, then MPS, then CPU. It selects a compute device for PyTorch. SAPIEN configures its renderer independently. |
| `scripts/`, `configs/`, `runs/` | Expose collection, download, training, and evaluation commands. Store versioned experiment settings in `configs/` and local outputs in `runs/`. |

## Data and tooling

Keep `tests/` alongside `src/` so discovery exercises the installed package. Root-level `configs/` holds experiment inputs that researchers edit and version independently of the library. Root-level `scripts/` holds repository commands and argument parsing. Put reusable behavior under `src/so101/` so commands and tests can import it.

See [Dataset releases](../data/README.md) for the LeRobot v3 layout and downloader. `scripts/download_dataset.py` defaults to the full release. `scripts/download_sim_demos.py` stages the curated training subset.

The Python workflow uses Python 3.12 and the shared `uv.lock`. The default environment supports simulation. `lerobot-data` adds DuckDB for export and parsing. `policy` adds PyTorch and torchvision for inference. `training` includes both and adds TorchRL. `data` adds boto3 for the downloader. [Dependency groups](../../pyproject.toml) · [Device and renderer checks](configuration.md#rendering-and-training-devices)
