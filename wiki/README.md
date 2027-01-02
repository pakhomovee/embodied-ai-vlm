# SO-101 project wiki

**For the single-arm bonus task**, [switch to Home Copy](home-copy-simulator.md) with `uv run --locked python -m scripts.home_copy_sim --inspect --view`. Press **3** to see the reference through the wrist camera.

**Explore the TA simulator** with `uv run --locked python -m scripts.view_ta --task sort`. The [free-camera guide](simulation/interactive-review.md) covers all three tasks. The [replay report](simulation/ta-refined.md) explains the 50/50 Lift, 85/100 Stack and 77/100 Sort results.

Start with the [GPU training runbook](training/runbook.md) to sync `lerobot-v3-bc-v1` with `scripts/download_sim_demos.py` and train separate Lift and Stack [action-chunk policies](policy/README.md). Read [how recovery works](data/README.md#how-the-replays-were-produced) for the distinction between demonstration replay and learned success. The [first run analysis](first_bc_failure_analysis.md) covers the earlier single-command model.

| Component | Start here |
|---|---|
| Architecture | [Repository layout](architecture/README.md) and [Hydra composition](architecture/configuration.md) |
| Physical SO-101 | [Home arm parameters, camera checks and tape verification](home_arm_params.md) · [Full-precision measurements](hardware/home-right.json) |
| Home Copy | [Run the single-arm simulator, change builds and connect a controller](home-copy-simulator.md) · [Run the camera-driven controller](home-copy-controller.md) · [Copy and repair a wall](home-wall.md) · [Wall on the physical TA console](home-wall-ta.md) · [Physical layout](home-copy.md) · [Six recorded demos](../dataset/home-pilot/README.md) |
| MT-01 home simulator | [Run Lift and Stack with the relocated iPhone and left-mounted wrist camera](home_simulator.md) |
| Simulation | [Station, cameras, physics and three task environments](simulation/README.md) · [Raster and path-traced galleries](simulation/gallery.md#render-modes-and-files) · [Interactive quality review](simulation/interactive-review.md) |
| Transfer experiment | [Shampoo-cap Lift, simulated grasp video and hardware comparison protocol](simulation/tasks/cap-lift.md) |
| MT-01 transfer | [Physical Lift results and 30-minute TA plan](equipment_overview.md) · [Home camera setup and Stack experiments](../experiments/mt01-home-to-ta.md) |
| Actuation | [Joint order, drive gains and initial poses](actuation/README.md) |
| TA calibration | [Three arm calibration hypotheses](calibration/ta_arm.md) · [MT-01 and MT-06 closed-loop results](calibration/ta_closed_loop.md) |
| Adapters | [Console inputs, outputs and timing](adapters/README.md) |
| Data | [LeRobot v3 inventory, backup and cloud verification](data/README.md) |
| Experiments | [Training history, paired outcomes, diagnostics and real-data audit](../experiments/README.md) |
| Policy | [Actor architecture, checkpoint and console inference](policy/README.md) |
| Training | [BC study](training/bc-study.md) · [Results](training/bc-results.md) · [GPU runbook](training/runbook.md) · [BC and PPO methodology](training/README.md) · [Progress dashboard](training/progress.md) |
| Evaluation | [Task success criteria, seeded comparison and real-robot evidence](evaluation/README.md) |

Keep the YAML default in its owning config and describe its units, frame, and effect on the component page. Distinguish handout measurements from modeling estimates. Record unresolved measurements alongside their evidence.
