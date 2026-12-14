# First BC and PPO runs

[Experiment register](README.md) · [Per-update log](records/learning-curves.csv) · [Eight detailed replays](../wiki/first_bc_failure_analysis.md)

**Question.** Could a single-command actor learn the tasks directly from human simulation recordings, then improve through on-policy interaction?

## Setup

The four CUDA runs at `7a22eeb` used seed 42. The `v3` in their names refers to the LeRobot dataset generation. Their actor checkpoints use format v1. The original demonstration split was 40 training and 10 validation episodes per task. Lift supplied 11,745 / 2,100 training / validation actions. Stack supplied 23,157 / 6,135. See [the parent ledger](records/parents.csv) for the later replay treatments of those same episodes.

- **BC.** A randomly initialized shared ResNet-18 pooled the current and preceding front and wrist frames at 192 × 144. The state input included both measured six-joint states and the previous target. A small MLP predicted one squashed Gaussian action. Adam minimized negative log likelihood (NLL) at 0.0003 for 20 epochs with batch size 64. Inference used the squashed location.
- **PPO.** Each task started from the selected BC actor. Two environments × 128 steps × 50 updates yielded 12,800 transitions per task. The settings allowed four optimization epochs with minibatches of 32, actor / critic learning rates of 0.00003 / 0.0003, clip 0.2, discount 0.998, GAE 0.95 and KL target 0.02.
- **Selection.** All 60 reports on the 12 fixed resets 300000–300011 recorded zero full successes. BC evaluated every epoch and broke ties by lower held-out NLL. PPO evaluated every fifth update. The starting BC actor was absent from PPO selection, so the first evaluated update survived every tie.

## Four selected actors

Each row uses `runs/<name>/best.pt` and the corresponding `test.json` on seeds 500000–500099. The viewpoint and target interface were shared across tasks. BC NLL values are from the selected epoch.

| Name | Selected | Train / validation NLL | Lift height by 300 / any time | Full success |
|---|---|---|---|---:|
| `lift-bc-v3-cu126-s42` | Epoch 12 | −10.149 / −4.016 | 3 / 4 | 1/100 |
| `lift-ppo-v3-cu126-s42` | Update 5 | — | 0 / 0 | 0/100 |
| `stack-bc-v3-cu126-s42` | Epoch 8 | −8.647 / −3.631 | — | 0/100 |
| `stack-ppo-v3-cu126-s42` | Update 5 | — | — | 0/100 |

BC training continued to reduce training NLL through the last epoch overall. At epoch 20 the validation NLLs had deteriorated to −0.683 on Lift and −0.725 on Stack. Neither model had learned reliable acquisition. For Stack, median final center distances were 72.7 mm for BC and 72.9 mm for PPO. All 200 Stack episodes timed out.

Both PPO runs recorded 32 training timeouts and zero successful episodes. All 50 updates per task logged a KL above the 0.02 cutoff. Median logged KL was 0.0395 for Lift and 0.0614 for Stack. The logged value is from the triggering minibatch. The logs do not establish how many optimizer steps were applied before each stop.

## Matched replay findings

| Reset | Finding |
|---|---|
| Lift 500035 | BC grasped at 2.30 s, cleared 5 cm at 5.50 s and completed at 9.15 s. PPO never contacted red. |
| Stack 500005 | Both missed the grasp. BC moved green 21.8 mm. |
| Stack 500013 | Both closed away from red and left the cubes in place. |
| Stack 500084 | PPO moved green by 40.5 mm. The small final separation masked a failed grasp. |

These are eight post-selected diagnostic replays. In the full BC report another Lift trial, 500056, held for 2.72 s before timeout. The original demos lacked a three-second operator hold, which limits direct supervision of that phase. The failed approach in the PPO replay occurred before a hold could matter.

**Decision.** Improve executable BC targets, acquisition diagnostics and visual features first. Any new PPO comparison should retain update zero as a candidate and measure how much optimization occurs before the KL stop. The later chunk study changed data, architecture, objective, selection and evaluation resets together. It cannot isolate the effect of pretraining alone.
