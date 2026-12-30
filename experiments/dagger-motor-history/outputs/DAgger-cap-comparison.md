# Removing the per-command shoulder limit

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

The 4° change limit comes from [our training settings](../trainer/configs/training.yaml#L6) and the release settings read by the [evaluation wrapper](https://github.com/pakhomovee/embodied-ai-vlm/blob/256cc90f64cde6bc86ef34b2b0f1ac2162949dc4/console/mt06_b/dummy_eval.py#L271). The supplied [TA policy adapter in degree mode](https://github.com/pakhomovee/embodied-ai-vlm/blob/256cc90f64cde6bc86ef34b2b0f1ac2162949dc4/guidance/track1_robot_console/scripts/policy_adapter.py#L85) checks absolute joint limits. The [physical simulator](https://github.com/pakhomovee/embodied-ai-vlm/blob/256cc90f64cde6bc86ef34b2b0f1ac2162949dc4/src/so101/simulator/motor_physics.py#L233) also has its own fitted motor response. These offline comparisons preserve absolute limits and leave the servo model, gripper, checkpoints and training settings untouched.

## How often could an ideal predictor match the label?

I held the recorded expert labels and states fixed for collection 22. At each decision I calculated the interval of effective targets in the training loss after calibration, clipping, and the recorded bias. I compared it to the label at arrival time. The test uses a tolerance of 0.001° and, like the loss, excludes random jitter.

| Shoulder change limit | Unreachable first shoulder targets | Share |
|---|---:|---:|
| 4° | 2,339 / 16,000 | 14.62% |
| 8° | 656 / 16,000 | 4.10% |
| No change limit | 265 / 16,000 | 1.66% |

The remaining targets require a command outside the absolute allowed range. The expert's behavior may also change if its own change limit is removed during new collection.

## What would the existing policies issue?

I selected one decision per original episode from collection 22, with 200 episodes per task. Sort has two arms, giving 800 first shoulder commands. The table shows the mean absolute difference in physical degrees between the biased command and the expert target at arrival. No weights were updated. The observations, histories and expert labels were identical across comparisons. These are training data, and this test cannot measure closed-loop success.

| Checkpoint | 4° | 8° | No change limit |
|---|---:|---:|---:|
| 9 | 2.68° | 5.29° | 9.76° |
| 22 | 5.40° | 8.20° | 9.66° |

Removing the change limit increased error on 713 of 800 round 22 shoulder commands and reduced it on 3. The others changed by at most 0.001°.

For the [recorded Lift decision](DAgger-command-caps.md), the round 21 actor proposed +22.45° when +7.73° would exactly compensate for bias. The training gradient pushed that proposal higher with the 4° limit. It pushed it lower at 8° and without a change limit. In those two cases the gradient at +7.73° was zero.

Reproduce both tables on CPU · [Original gradient probe](../audit/command_caps.py)
