# Project layout

The component packages, data directories, and dataset download command are in place. The shared interface module and the collection, training, and evaluation commands are planned. [Setup and test command](../../README.md#simulation-smoke-test) · [Simulation specification](../simulation/README.md)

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
    interfaces.py
    simulator/
    actuator/
    policy/
    trainer/
    data/
    evaluation/
    utils/
        device.py             # PyTorch device selection
        s3.py                 # Verified, retryable release downloads
scripts/
    download_dataset.py
    collect.py
    train.py
    evaluate.py
configs/                      # Versioned experiment settings
dataset/
    manifests/                # Versioned release manifests
    real/<task>/<version>/    # Downloaded course demonstrations
    sim/                      # Locally collected trajectories
runs/                         # Checkpoints, metrics, and rollout videos
```

## Component responsibilities

| Proposed path | Responsibility |
|---|---|
| `src/so101/interfaces.py` | Define the observation fields, action shapes, units, and joint ordering used at the policy boundary. |
| `src/so101/simulator/` | Own the SAPIEN scene, cameras, task resets, physics stepping, and success predicates. |
| `src/so101/actuator/` | Translate joint targets in degrees and gripper opening in percent into simulator drive targets. |
| `src/so101/policy/` | Predict action targets from RGB, the prompt, and proprioception. |
| `src/so101/trainer/` | Fit policies and save the configuration and normalization statistics needed to load each checkpoint. |
| `src/so101/data/` | Read and write episodes and construct training samples. |
| `src/so101/evaluation/` | Run seeded rollouts and aggregate outcomes per task. |
| `src/so101/utils/` | Share device selection and S3 downloads across entry points. `pick_device()` prefers CUDA, then MPS, then CPU. It selects a compute device for PyTorch. SAPIEN configures its renderer independently. |
| `scripts/`, `configs/`, `runs/` | Expose collection, download, training, and evaluation commands. Store versioned experiment settings in `configs/` and local outputs in `runs/`. |

## Data and tooling

Keep `tests/` alongside `src/` so discovery exercises the installed package. Root-level `configs/` holds experiment inputs that researchers edit and version independently of the library. Root-level `scripts/` holds repository commands and argument parsing. Put reusable behavior under `src/so101/` so commands and tests can import it.

See [Dataset releases](../data/README.md) for the manifest format, storage settings and verified download command.

The Python workflow uses Python 3.12, `uv`, a root `pyproject.toml`, and `uv.lock`. The default environment supports simulation. The `data` extra adds boto3. Training dependencies will be added with the trainer. The bucket name, release prefix, and complete course dataset schema are still open.
