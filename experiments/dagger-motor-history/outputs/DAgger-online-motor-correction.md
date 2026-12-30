# Test-time motor correction

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

**Keep correction separate from DAgger.** The fixed correction helped when the learned motor response was active. It also lost three successes on the stock simulator. The experiment provides no evidence yet that enabling correction by default improves real-robot transfer.

I froze actor 0 from round 82 and used the [same 11 starts and time limits](DAgger-motor-adaptation.md) for every complete comparison. Each cell shows successful episodes. These are single-actor scores. The earlier [ensemble results](DAgger-fixed-correction-quick.csv) used a different policy.

| Motor response | Correction | Lift | Stack | Sort | Total |
|---|---|---:|---:|---:|---:|
| Stock | Off | 5/5 | 3/3 | 2/3 | **10/11** |
| Stock | Fixed four-tick | 5/5 | 2/3 | 0/3 | 7/11 |
| Stock | Reference v1 | 4/5 | 1/3* | 1/3 | 6/11* |
| Learned | Off | 0/5 | 0/3 | 0/3 | **0/11** |
| Learned | Fixed four-tick | 4/5 | 2/3 | 0/3 | 6/11 |
| Learned | Reference v1 | 4/5 | 1/3* | 1/3 | 6/11* |
| Learned | Online fit, interrupted | 0/5 | 0/3 | — | 0/8 completed |

\* The first reference model used Lift’s drive settings for Stack. The starred scores document that implementation. The corrected version still needs a closed-loop comparison. I stopped the online fit before Sort to release the GPU.

## What the corrections did

- **Fixed four-tick** adds a smoothed estimate of the difference between the target sent four ticks ago and current feedback. Clip the estimate to ±5° per joint before applying a 25% update. This restored six successes on learned motors. The left arm never grasped green in the three Sort trials.
- **Reference v1** predicts free-space motion from sent commands using a copy of the training arm. It estimates extra lag and response speed from joint velocities before correcting residual error. On learned motors the left hand grasped green in two of the three Sort trials and completed one. Contact can also cause deviations from free-space predictions, so correction may push against the object.
- **Online fit** estimates a first-order response from joint commands and positions alone. It tests delays of 0–8 ticks, fits on older observations and checks the most recent four transitions. It only applies a bias estimate after repeated improvement over a zero-bias fit and agreement across plausible delays. It fades when uncertain. It rejected pure delay in synthetic checks and still failed the eight completed learned-motor trials. A constant offset model does not explain all tracking behavior.

All three respect joint and slew limits and leave gripper commands unchanged. They use no object coordinates, success flags, contact labels or action rules tied to task phases. The frozen reference comes from the training configuration. It has no access to the benchmark’s motor model.

## Stack reference correction

I initially picked the reference drive by arm count. Both Lift and Stack use one arm, but the training simulator assigns different gains to each. The corrected code now loads the nominal training configuration for the policy’s task before the test scene is created. The feedback calculation stays identical across tasks. The DAgger training simulator already selected the correct settings.

| Task | Stiffness / damping | Stock gap closed per tick | Learned gap closed per tick | Stock reference error | Learned reference error |
|---|---:|---:|---:|---:|---:|
| Lift | 80 / 8 | 28.3% | 22.0% | 0.012° | 1.19° |
| Stack | 210 / 9 | 54.0% | 20.7% | 0.0125° | 2.97° |
| Sort | 80 / 8 | 27.7% | 20.5% | 0.105° | 1.53° |

I replayed the first 24 commands of each of the 22 uncorrected traces on CPU. For each episode, the gap fraction is the fitted slope of measured joint change against current command minus current position across the five arm joints. The table averages those slopes by task. Transport delay, motion and bias can all affect the slopes. They do not directly measure physical motor gains.

On stock Stack, the correct drive reduced mean absolute prediction error from **1.7815° to 0.0125°**. On learned Stack the discrepancy increased from 1.35° to 2.97° because the corrected reference arm moves faster. This comparison reuses the recorded commands, so it cannot tell us whether the new correction will improve task completion.

## Next comparison

Keep the controller fixed and repeat the three paired Stack starts after GPU use resumes. The prepared `profiled` comparison accepts `--task stack` for both stock and learned motors. For a transfer claim, reserve new starts with independent actuator disturbances and report regressions separately. The current repeated starts are diagnostic only.

[Episode results](DAgger-correction-comparison.csv) · [CPU reference replay](DAgger-reference-audit.csv) · [Separate correction code](../archive/correction) · [Original Sort diagnosis](DAgger-Sort-diagnosis.md)
