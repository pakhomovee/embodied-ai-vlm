# SO-101 model studies

The streamed [Lift DAgger run](../README.md#reproduce-the-lift-run) uses A1. The architecture studies below have their own datasets, seed ranges and evaluation protocol. Their scores describe those experiments.

| Study | What changes | Design and evidence |
|---|---|---|
| Single command | Pooled ResNet-18 and squashed Gaussian prediction | [Baseline](single-command.md) |
| A0, A1, A3 | No previous command, full command or gripper only | [Chunk decoder](../wiki/training/bc-study.md#deterministic-chunk-actor) · [Results](chunk-bc.md) |
| A2, hybrid | Command-relative chunks or relative arm with absolute gripper | [Encoding equations](../wiki/training/bc-study.md#deterministic-chunk-actor) |
| B0, B1 | Deterministic ACT or ACT with a variational posterior during training | [ACT design](../wiki/training/bc-study.md#reduced-act-reference) · [Diagnostics](diagnostics.md) |
| Auxiliary heads | Camera localization, grasp and alignment supervision | [Visual targets](../wiki/training/bc-study.md#optional-visual-supervision) |
| Residual | A shared correction to a frozen plan, with optional feature standardization | [Checkpoint formats](../wiki/policy/README.md#residual-actors-checkpoints-v3-and-v4) |
| M0–M2, R0–R1 | Real and simulated data mixtures, linear absolute and measured-relative arm heads | [Study plan](mixed-bc-plan.md) · [Target masks](../wiki/data/real-bc.md) |
| D0–D4 | Changes to which attempts supply training examples | [Demonstrations](demonstrations.md) · [Acquisition and recovery](demonstration-recovery.md) |
| D5–D7 | Stable placement cutoffs, reconstructed segments and shared pickup pretraining | [Segment study](stack-segmentation.md) |

Start with the [training commands](../wiki/training/runbook.md), [evaluation protocol](../wiki/evaluation/README.md) and [historical BC results](../wiki/training/bc-results.md). The [numerical records](records/README.md) preserve the reported BC runs and demonstration audits.
