# SO-101 manipulation

The [motor-history DAgger experiment](experiments/dagger-motor-history/README.md) includes the [training design and round scores](experiments/dagger-motor-history/spec.md), a reproducible recipe and the [round 16 checkpoint](https://huggingface.co/StanleyYang/so101-multitask-dagger-motor-history/tree/round-16).

Start with the [project wiki](wiki/README.md) for the simulation specification, policy architecture, and course references.

The [experiment register](experiments/README.md) covers the BC and PPO runs, measured results, demonstration provenance and real-data compatibility. See the [behaviour cloning study](wiki/training/bc-study.md) for the design and the [LeRobot v3 download and BC runbook](wiki/training/runbook.md) for GPU commands.

Use the [results dashboard](wiki/training/progress.md) to compare experiments and download charts. The GPU launcher saves a shareable `runs/bc-v3/results.zip` with offline HTML, CSV tables and JSON.

Run the [mixed simulation and real BC study](experiments/mixed-bc-plan.md) with `bash scripts/run_mixed_bc_vm.sh` on the [GPU VM](wiki/training/runbook.md#mixed-data-and-measured-pose-study). It compares three data mixtures before testing arm targets relative to the measured pose. The separate study archive is `runs/bc-mixed-v1/results.zip`.

To operate the simulated arm or record a demonstration, see the [Lift](wiki/simulation/tasks/lift.md#run-or-record-an-episode), [Stack](wiki/simulation/tasks/stack.md), and [Sort](wiki/simulation/tasks/sort.md) recording guides.

## Choose a simulator

After [graphics setup](#simulation-smoke-test), run one of these commands from the repository root. These commands work offline without a connected arm, camera, demonstration archive or policy checkpoint.

| Goal | Command |
|---|---|
| Run [Home Copy](wiki/home-copy-simulator.md) with one arm, eight supply cubes and a reference tower | `uv run --locked python -m scripts.home_copy_sim --inspect --view` |
| Explore a static [textured station scan](wiki/simulation/walkthrough-reconstruction.md) | `uv run --locked python -m scripts.view_ta --setup station_8490 --scan` |
| Inspect the articulated arms at the second station | `uv run --locked python -m scripts.view_ta --setup station_8491 --walkthrough-pose --lighting walkthrough` |
| Render the [home Lift setup](wiki/home_simulator.md) with the shelf iPhone and left-mounted wrist camera | `uv run --locked --extra policy python -m scripts.home_simulator` |

The older MT-01 home renderer writes four PNGs to `output/home-simulator/` and exits. For Stack, append `--task stack --layout 5 --out output/home-simulator/stack`. The [robot console](console/README.md) and hardware launchers have separate setup instructions and can command a physical arm.

For **Lift, Stack and Sort with π0.5**, use the [TA console interface and simulator runner](wiki/simulation/ta-policy-interface.md). The [physical drive](wiki/simulation/physical-drive.md) replays recorded position targets with finite-torque servos and PhysX contacts.

For closed-loop tests with TA position commands, use the optional [Phase 3b learned motor response](wiki/simulation/motor-response.md). It runs on the CPU and leaves the default simulator drive unchanged.

## Fly around the TA simulator

The [video-based TA reconstructions](wiki/simulation/walkthrough-reconstruction.md) include both textured station scans, articulated walkthrough poses and the measured real-to-sim scorecard.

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

From the repository root, check station reconstruction and camera timing with the GPU renderer.

```sh
uv run --locked python -m unittest discover -s tests -p 'test_walkthrough_reconstruction.py' -v
uv run --locked python -m unittest discover -s tests -p 'test_camera_timing.py' -v
```

`uv` sets up the Python 3.12 environment from `uv.lock`. For the full suite, run `python -m unittest discover -s tests -v` in a configured development environment. Some console and policy tests require additional packages, local checkpoints and recordings under `runs/`. Links into `runs/` and generated previews under `output/` in the wiki refer to local artifacts.
