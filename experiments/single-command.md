# Single-command BC baseline

[Epoch results](records/learning-curves.csv) · [Test episodes](records/episodes.csv)

## Setup

The two BC runs at `7a22eeb` used seed 42. The `v3` in their names refers to the LeRobot dataset generation. Their actor checkpoints use format v1. The original demonstration split was 40 training and 10 validation episodes per task. Lift supplied 11,745 / 2,100 training / validation actions. Stack supplied 23,157 / 6,135. See [the parent ledger](records/parents.csv) for the later replay treatments of those same episodes.

- **BC.** A randomly initialized shared ResNet-18 pooled the current and preceding front and wrist frames at 192 × 144. The state input included both measured six-joint states and the previous target. A small MLP predicted one squashed Gaussian action. Adam minimized negative log likelihood (NLL) at 0.0003 for 20 epochs with batch size 64. Inference used the squashed location.
- **Selection.** Both actors scored zero full successes on the 12 selection resets from 300000 through 300011. The lowest validation NLL broke the ties.

## Selected checkpoints

Each row uses `runs/<name>/best.pt` and the corresponding `test.json` on seeds 500000–500099. The viewpoint and target interface were shared across tasks. BC NLL values are from the selected epoch.

| Name | Selected | Train / validation NLL | Lift height by 300 / any time | Full success |
|---|---|---|---|---:|
| `lift-bc-v3-cu126-s42` | Epoch 12 | −10.149 / −4.016 | 3 / 4 | 1/100 |
| `stack-bc-v3-cu126-s42` | Epoch 8 | −8.647 / −3.631 | — | 0/100 |

BC training continued to reduce training NLL through the last epoch overall. At epoch 20 the validation NLLs had deteriorated to −0.683 on Lift and −0.725 on Stack. Neither model had learned reliable acquisition.
