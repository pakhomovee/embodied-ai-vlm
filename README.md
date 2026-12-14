# SO-101 DAgger

This branch trains a Lift student from scripted demonstrations, then labels states reached by the student in simulation. The policy sees only RGB, measured joints and its causal history. The [v4 teacher](src/so101/expert/lift.py) can use simulator geometry, velocity and contact data. [Replay checks](src/so101/expert/branches.py) verify each student state before the teacher generates a target chunk.

## Setup

Use Python 3.12, a working SAPIEN Vulkan renderer and CUDA for the streamed A1 run. Start at the repository root. The first BC run loads pretrained ResNet-18 weights.

```bash
uv sync --locked --extra training
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
```

## Reproduce the Lift run

Use a new directory under `runs/` for each independent experiment. All commands below run in that directory. The generator stores the two resized camera views losslessly alongside applied commands, measured joints and phase names. The student receives no phase labels as input.

```bash
mkdir runs/lift-a1
cd runs/lift-a1
python -m scripts.lift_dagger.generate --workers 6
python -m scripts.lift_dagger.train_stream
python -u -m scripts.lift_dagger.aggregate > dagger.log 2>&1
python -u -m scripts.lift_dagger.aggregate --extend > dagger-10.log 2>&1
```

BC can start while generation is running. It waits for successive blocks of 20 complete episodes. One phase-balanced epoch trains A1 with batches of 32. Each of the first five DAgger rounds collects 100 autonomous rollouts, samples up to 20 decisions per rollout, and trains for 250 AdamW updates with a frozen encoder. Each batch combines 24 original examples with eight corrections drawn from all rounds so far.

The extension restores the round 5 actor, optimizer and previous correction files. Rounds 6–10 revisit the same five groups of 200 BC demonstrations with fresh sampling. Run the same command again to resume an interrupted stage in its original directory. Keep the data, manifests and optimizer checkpoints together. The actor alone suffices for inference.

| Purpose | Reset seeds |
|---|---|
| Successful BC demonstrations | 1200000–1200999 |
| Offline validation | 1201000–1201099 |
| Autonomous validation and checkpoint selection | 1300000–1300099 |
| DAgger training | 1400000–1400999 |
| BC versus the first selected checkpoint | 1500000–1500299 |
| Round 5 versus the extension selection | 1600000–1600299 |

The generator retries an unsuccessful demonstration at an offset of 10,000 seeds. The manifest records the accepted seed. Autonomous success requires a stable three-second hold by action 390. The selected checkpoints are `dagger/best.pt` and `dagger/best-10.pt`. Each round also retains its own `actor.pt` and `optimizer.pt`. The extension preserves the original test results.

After BC validation, open the monitor from a second shell with the same exported paths and run directory. Visit [the local dashboard](http://127.0.0.1:8787/).

```bash
uv run --no-project --with matplotlib python -m scripts.lift_dagger.dashboard
```

## Architectures and other starting checkpoints

The [model index](experiments/README.md) links each variant to its design notes, results and [training commands](wiki/training/runbook.md). The [architecture study](wiki/training/bc-study.md) describes the shared backbone, action representations and supervision. [BC training](scripts/train_bc.py) and [architecture comparisons](scripts/run_bc_study.py) retain the single-step RGB actor, A0–A3 and hybrid chunk actors, deterministic and variational ACT, and optional auxiliary heads. The [mixed study](scripts/run_mixed_bc.py) covers the linear absolute and measured-relative heads, including Lift and Stack evaluation. The [policy module](src/so101/policy/actor.py) also loads residual checkpoints.

A1 uses 192 × 144 front and wrist images five commands apart, both joint measurements and the last issued command. It predicts 30 absolute actions and executes five at a time. The streamed run above uses this specific architecture. For a queued Lift chunk policy trained on prepared LeRobot data, use the separate [manifest-based DAgger trainer](wiki/training/dagger.md). Its data format, schedule and sampling differ from the streamed recipe.
