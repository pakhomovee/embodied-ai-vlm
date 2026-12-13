# SO-101 project wiki

Start with the [GPU training runbook](training/runbook.md) to stage LeRobot v3, train the Lift and Stack policies, and compare BC and PPO. The [first run analysis](first_bc_failure_analysis.md) documents the dedicated-server results, replay traces, and next training experiment.

| Component | Start here |
|---|---|
| Architecture | [Repository layout](architecture/README.md) and [Hydra composition](architecture/configuration.md) |
| Simulation | [Station, cameras, physics and three task environments](simulation/README.md) · [Raster and path-traced galleries](simulation/gallery.md#render-modes-and-files) · [Interactive quality review](simulation/interactive-review.md) |
| Actuation | [Joint order, drive gains and initial poses](actuation/README.md) |
| Adapters | [Console inputs, outputs and timing](adapters/README.md) |
| Data | [LeRobot v3 inventory, backup and cloud verification](data/README.md) |
| Policy | [Actor architecture, checkpoint and console inference](policy/README.md) |
| Training | [GPU runbook](training/runbook.md) · [BC and PPO methodology](training/README.md) · [Progress dashboard](training/progress.md) |
| Evaluation | [Task success criteria, seeded comparison and real-robot evidence](evaluation/README.md) |

Keep the YAML default in its owning config and describe its units, frame, and effect on the component page. Distinguish handout measurements from modeling estimates. Record unresolved measurements alongside their evidence.
