# Four-hour DAgger run

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

**Completed through round 13** · 29 Dec 2026, 16:16 HKT
Budget 12:18:49–16:18:49 HKT, 29 December 2026 · RTX 4090 Laptop GPU · One actor · No external correction

**Best repeated test** — Round 9 scored **7/11**. Lift 5/5 · Stack 2/3 · Sort 0/3. The starting actor scored 0/11.

**Latest** — Round 13 scored **5/11**. Lift 4/5 · Stack 0/3 · Sort 1/3.

Training and the repeated tests finished at 16:06:54 HKT. With 11 min 55 s left, the runner stopped before starting another round. I used the remaining budget for additional tests and verification. All 7,922 training episodes came from fresh simulations. [Training details](#training-data)

## Final check on 11 reserved starts

**Round 9 scored 9/11** · Lift 5/5 · Stack 2/3 · Sort 2/3. Round 0 scored 0/11 (Lift 0/5 · Stack 0/3 · Sort 0/3).

The selection rule and episode IDs were recorded before running this check. I selected the earliest checkpoint with the highest total on the repeated starts. Neither the additional starts nor these 11 reserved starts affected selection. All use the same simulator preset. [Reserved episodes](DAgger-confirmation.csv)

Seed 2026122901. Lift [9, 20, 26, 39, 42], Stack [8, 48, 73], Sort [8, 48, 88]. Stack and Sort draw from the archive’s held-out split. Lift uses its regression set. These are new starts for the policy comparison. The simulator itself was calibrated with TA data.

**Range on reserved starts** · Against the per-task, per-arm and per-joint extremes in all training rollouts through round 9, the counts outside were 0/70 episode biases, 0/22,890 tracking errors, 0/22,820 changes in error and 0/62 estimated delays. The motor comparisons use a four-tick offset. Repeated readings in one trajectory are correlated. [Joint breakdown](DAgger-confirmation-ranges.csv)

**Motor history on reserved starts** · At each replan, I checked each arm’s nonempty history against the training windows used through round 9. Tracking errors went outside the observed training range in **0 of 912** histories. Across all inputs to this branch, 3 histories exceeded a bound, including 0 of 842 from one second onward.

Comparing whole sequences, 870/870 full histories fell within the distance threshold measured on training probes. Replans from one trial are correlated. This measures input coverage only. [By task and arm](DAgger-confirmation-history.csv) · [How the thresholds were set](#randomization-coverage)

**Reserved failures** · Stack 48 lifted red and reached green. Red never had support from green and a released gripper at the same time. The closest horizontal offset while raised was 19.2 mm. Sort 88 had arm-to-arm contact during 945 of 1350 commands. The longest continuous contact lasted 18.2 s. Joint and step limits allowed this contact. [Replayed stages](DAgger-confirmation-stages.csv) · [Arm contacts](DAgger-sort-contacts.csv)

In the successful reserved Sort trials, the robot grasped and placed green. Its maximum clearance was 13.11 mm, 19.83 mm. The task counts placement even when the cube stays below 20 mm.

**Across 33 distinct starts** · 24/33 overall. Lift 15/15 · Stack 5/9 · Sort 4/9. The repeated and additional sets were already visible during development. Use the reserved set above for the independent checkpoint comparison.

**Extended Lift test** · In 15/15 starts, the gripper held the cube at least 5 cm above the table for three seconds from the first crossing. In 13/15, it also met the simulator’s three-second stillness criterion during the trial. [Hold results](#does-the-cube-stay-up)

**Coverage when round 9 was saved** · In 960 matched stress replays from rounds 2–9, 60/60 arm checks reached 1× the latest simulator’s 95th percentile. The 2× counts were 20/20 for bias, 19/20 for tracking error, 0/20 for changes per tick. This comparison excludes all later rounds. Measurements by joint

**Gripper coverage through round 9** · On the same requested gripper openings, 7/8 comparisons covered the latest simulator’s 95th percentile. Lift right at lag 1 had 13.99 vs 14.88 percentage points of opening error. The training simulator retained its original gripper response. Gripper measurements

**Next experiment** · Keep the command history and arm noise ranges. Vary gripper response separately and sample more Sort decisions during the left arm’s approach and closing phase. Test each change separately and track both green pickups and sustained contact between arms. Inspect the contact traces before any hardware test.

**Motor coverage through round 13** · 60/60 matched comparisons reached the latest simulator’s 95th percentile, 39/60 reached twice that value, and 49/60 included both signed extremes. [Details and limits](#randomization-coverage)

## Same 11 starts in the latest simulator

Physical servos, station 8490, fitted wrist cameras and `ta-rgb-v1` at `256cc90`. Each checkpoint uses identical starts and 10, 13 and 45 second limits for Lift, Stack and Sort. Ties go to the earliest round. These repeated tests guide selection and cannot establish real-robot success.

| Checkpoint | Lift | Stack | Sort | Total | Stack red grasp | Sort red placed | Sort green grasp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 0 | 0/5 | 0/3 | 0/3 | **0/11** | 0/3 | 0/3 | 0/3 |
| Round 1 | 5/5 | 0/3 | 0/3 | **5/11** | 2/3 | 2/3 | 0/3 |
| Round 2 | 4/5 | 0/3 | 0/3 | **4/11** | 3/3 | 1/3 | 0/3 |
| Round 3 | 4/5 | 0/3 | 0/3 | **4/11** | 3/3 | 1/3 | 0/3 |
| Round 4 | 5/5 | 0/3 | 0/3 | **5/11** | 3/3 | 1/3 | 0/3 |
| Round 5 | 5/5 | 0/3 | 0/3 | **5/11** | 3/3 | 2/3 | 1/3 |
| Round 6 | 5/5 | 0/3 | 0/3 | **5/11** | 3/3 | 3/3 | 0/3 |
| Round 7 | 5/5 | 1/3 | 0/3 | **6/11** | 3/3 | 3/3 | 0/3 |
| Round 8 | 5/5 | 1/3 | 0/3 | **6/11** | 3/3 | 3/3 | 0/3 |
| Round 9 | 5/5 | 2/3 | 0/3 | **7/11** | 3/3 | 3/3 | 1/3 |
| Round 10 | 5/5 | 1/3 | 0/3 | **6/11** | 3/3 | 3/3 | 0/3 |
| Round 11 | 5/5 | 0/3 | 1/3 | **6/11** | 2/3 | 2/3 | 1/3 |
| Round 12 | 4/5 | 0/3 | 1/3 | **5/11** | 2/3 | 1/3 | 1/3 |
| Round 13 | 4/5 | 0/3 | 1/3 | **5/11** | 2/3 | 2/3 | 0/3 |

Grasp counts include brief grasps. Sort placement records the end of the episode. Lift counts the first grasped 5 cm crossing. Stack requires a stable release and Sort requires both cubes placed.

## Where attempts stopped

These diagnostics replay the actual test commands with the latest physical servos. Each replay matched every original sensor reading within 0.0001° or 0.0001 opening percentage points. A sustained pickup means the jaws held the cube at least 20 mm above the table continuously for half a second. A placement can occur without that pickup, for example by pushing a cube.

| Round | Task and cube | Any grasp | Sustained pickup | Reached target | Released at target at end | Task success |
|---|---|---:|---:|---:|---:|---:|
| 9 | Stack red | 3/3 | 3/3 | 3/3 | 2/3 | 2/3 |
| 9 | Sort red | 3/3 | 2/3 | 3/3 | 3/3 | 0/3 |
| 9 | Sort green | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 13 | Stack red | 2/3 | 2/3 | 2/3 | 0/3 | 0/3 |
| 13 | Sort red | 2/3 | 1/3 | 2/3 | 2/3 | 1/3 |
| 13 | Sort green | 0/3 | 0/3 | 1/3 | 1/3 | 1/3 |

Stack counts any time green supported red. Sort counts a cube fully in its assigned zone. Stack needs a stable release and Sort needs both cubes placed together. [All stages by episode](DAgger-stages.csv)

## Does the cube stay up?

The course Lift task ends when the grasped cube clears 5 cm. A second test used the latest simulator’s 13-second Lift Hold preset. Each trial matched every command and joint reading through the end of the original test. The policy kept running with the same inputs and no correction.

| Round | Starts | Standard Lift | Stayed up 3 s from crossing | Any 3 s elevated | 3 s still | Best still interval |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Repeated | 5/5 | 5/5 | 5/5 | 0/5 | 0.65 s |
| 6 | Repeated | 5/5 | 4/5 | 4/5 | 0/5 | 0.62 s |
| 7 | Repeated | 5/5 | 5/5 | 5/5 | 0/5 | 2.42 s |
| 9 | Repeated | 5/5 | 5/5 | 5/5 | 4/5 | 3.00 s |
| 9 | Different | 5/5 | 5/5 | 5/5 | 4/5 | 3.00 s |
| 9 | Reserved | 5/5 | 5/5 | 5/5 | 5/5 | 3.00 s |
| 13 | Repeated | 4/5 | 4/5 | 4/5 | 0/5 | 2.83 s |
| 13 | Different | 5/5 | 5/5 | 5/5 | 0/5 | 1.64 s |

Elevated means continuously grasped and at least 5 cm clear. The stillness test also requires drift within 10 mm and filtered speeds at most 20 mm/s and 0.25 rad/s. These diagnostics do not change the standard scores. [Per-trial intervals](DAgger-lift-hold.csv)

On the same ten repeated and additional starts, round 9 passed standard Lift 10/10 times and held still for three seconds 8/10 times. Round 13 scored 9/10 and 0/10 respectively. This comparison excludes the five reserved Lift starts.

## Decoder outputs and motor limits

On round 11, Lift start 28, the raw shoulder lift prediction at tick 59 was -111.56° with history and -567.65° with history removed from the same input. Both were below the wrapper’s -100° policy limit. A replay reproduced the recorded commands and joint readings within 0.0001°. The issued target in follower coordinates moved from -87.40° to -91.40° (-4.00°). The masked prediction in this comparison was diagnostic only. Trace

The audit checks the actual targets for each arm against the follower bounds and the configured step limits (3°, 4°, 4°, 3°, 3° and 10 gripper points). Every saved command in the repeated and additional tests passed. Keep the wrapper when using these checkpoints. The raw decoder has no joint bounds.

## Additional checks

The second set uses 11 different initial scenes, chosen by episode ID before scoring. A masked test, where listed, clears command history throughout the original 11 starts. All use the same latest simulator.

| Test | Round | Lift | Stack | Sort | Total |
|---|---:|---:|---:|---:|---:|
| Different starts | 0 | 0/5 | 0/3 | 0/3 | **0/11** |
| Different starts | 1 | 2/5 | 0/3 | 0/3 | **2/11** |
| Different starts | 4 | 5/5 | 0/3 | 3/3 | **8/11** |
| Different starts | 7 | 5/5 | 1/3 | 1/3 | **7/11** |
| Different starts | 9 | 5/5 | 1/3 | 2/3 | **8/11** |
| Different starts | 13 | 5/5 | 0/3 | 1/3 | **6/11** |
| Masked history | 1 | 5/5 | 0/3 | 0/3 | **5/11** |
| Masked history | 4 | 2/5 | 1/3 | 0/3 | **3/11** |
| Masked history | 7 | 3/5 | 0/3 | 0/3 | **3/11** |
| Masked history | 9 | 0/5 | 0/3 | 0/3 | **0/11** |

**Does the policy use command history?** The same checkpoint was run twice from the same starts. Only the input to the 16-step motor-history branch changed. The image and joint-state histories were still available.

| Round | With history | Masked | Won only with history | Won only when masked |
|---:|---:|---:|---:|---:|
| 1 | 5/11 | 5/11 | 0 | 0 |
| 4 | 5/11 | 3/11 | 3 | 1 |
| 7 | 6/11 | 3/11 | 3 | 0 |
| 9 | 7/11 | 0/11 | 7 | 0 |

Masking tests reliance on the input at evaluation time. Measuring the effect of training with history would require a separate training run under the same conditions.

**Do the issued commands matter?** Round 9 scored 7/11 with the full history, 4/11 with measured motion alone (Lift 4/5 · Stack 0/3 · Sort 0/3), and 0/11 with this input branch disabled. All three conditions produced identical commands for the first five steps within 0.0001° or 0.0001 opening percentage points.

For the measured-motion check, I kept every valid joint reading and replaced each stored command with the next measured position. That makes the apparent tracking error zero and retains the measured motion. The simulator still received the actual policy commands. The altered histories can be unusual for the network, so the test cannot isolate the benefit of any one feature during training.

**Across both sets**

| Checkpoint | Lift | Stack | Sort | Combined |
|---|---:|---:|---:|---:|
| Round 0 | 0/10 | 0/6 | 0/6 | **0/22** |
| Round 1 | 7/10 | 0/6 | 0/6 | **7/22** |
| Round 4 | 10/10 | 0/6 | 3/6 | **13/22** |
| Round 7 | 10/10 | 2/6 | 1/6 | **13/22** |
| Round 9 | 10/10 | 3/6 | 2/6 | **15/22** |
| Round 13 | 9/10 | 0/6 | 2/6 | **11/22** |

The highest combined score was **15/22**, reached by Round 9. The second set is small and has been used to compare checkpoints. Treat these as exploratory results.

In round 9’s six Sort trials, the closest sampled distance from the left grasp centre to the green cube was 3.8–15.2 mm in 3 that grasped green and 19.0–147.5 mm in 3 that missed green. Each measurement stops at the first grasp or timeout. This describes the approach and cannot isolate the effects of perception and motor tracking. [Sort approaches](DAgger-sort-approach.csv)

## Why Sort can fail before closing

In 5/6 test starts, the pair of cube positions fell within the 95th percentile of nearest-scene distances from withheld training scenes. The cutoff was 16.5 mm, measured by the larger of the two horizontal offsets to corresponding cubes. The comparison uses four blocks per round as the reference and the fifth as a check. Orientation, arm pose and appearance can still differ. [Starting positions](DAgger-sort-xy.csv)

The expert sends the right arm for red first and usually waits before sending the left arm for green. Of 52,000 distinct Sort windows, 11,519 included a left-arm closing phase (22.2%), compared with 16,277 on the right (31.3%). These counts describe expert labels before replay weighting. [Arm and phase counts](DAgger-sort-labels.csv)

**Example from round 9, Sort 36** · A training scene matched both cube positions within 5.7 mm. The closest commanded left grasp point stayed 143.9 mm from green. The measured point stayed 147.5 mm away, and the jaw never received a closing transition. This case shows a problem in the requested motion itself. Feedback during the approach could have influenced those requests.

## Training data

Actor 0 from round 82 was restored with a zero-gated 16-step command-history GRU. It reproduced all 12,600 baseline action values exactly. The optimizer and replay started empty. All 7,922 training episodes came from this run’s original simulator with moderate randomization. No old examples or TA rollouts entered training.

**156,000 distinct decisions**, with 4,000 per task per round. Each round uses one complete pass plus 12,000 prioritized draws. Including 542,976 replay draws from earlier rounds of this run, the total is 854,976 draws and 13,359 optimizer updates.

Each round provided 30% clean, 50% moderate and 20% stress windows on the first pass. Actual shares including priority and replay draws were Clean 24.7% · Moderate 50.8% · Stress 24.5%. The [draw breakdown](DAgger-motor-draws.csv) also lists rollout outcomes for each preceding actor while collecting data in the original simulator.

The stress shoulder bias widened in round 2. Additional mount and wrist camera variation began in round 3. Filtered home-pose variation began in round 4. The validation domain informed these ranges. No TA image, action or initial pose was inserted in training. Several changes occurred together, so the score change cannot be attributed to history alone.


**Stability under stress during collection.** The original training simulator requires three seconds with at most 3 mm of drift and 3° of rotation. Of 520 high-noise Lift rollouts, the expert observing the student entered the hold phase in 407. That phase requires grasp, height and a pose check. The student satisfied the full stability test in 0 rollouts. These counts come from the preceding actors while collecting each round’s data. [Lift by motor condition](DAgger-lift-collection.csv)

## What command history tells the policy

I checked round 12’s auxiliary predictions on the fresh decisions it collected before round 13 trained on them. The predictions use at least five of the last 16 command and response pairs. The labels are the sampled extra bias and delay in the training simulator. These two estimates are training diagnostics. The actor receives the learned history representation directly.

| Motor condition | Decisions | Bias MAE | MAE guessing zero | Exact delay | Always guessing zero delay | Delay balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 3,515 | 0.60° | 0.00° | 99.1% | 100.0% | One class |
| Moderate | 5,899 | 0.97° | 2.51° | 45.9% | 22.4% | 44.3% |
| Stress | 2,390 | 1.89° | 3.02° | 40.4% | 22.5% | 38.4% |

Balanced accuracy averages accuracy across the five true delays from zero through four ticks. Uniform guessing scores 20% in expectation. The decision windows overlap within rollouts, so these counts do not represent independent tests. The [detailed history audit](DAgger-command-history.csv) splits full 16-tick windows at 5° of command span in any joint.

## Randomization coverage

Across **1,440 matched stress replays** from round 2 onward, training covered the latest simulator’s absolute 95th percentile in **60/60** checks and reached **2× in 39/60**. The smallest ratio was 1.08× for lift right shoulder pan change. The full observed signed range was covered in 49/60.

These checks use the same joint commands in both simulators, split by task and arm. Five joints × four task–arm combinations × three measures give 60 checks. The measures are episode median error, tracking error and tick-to-tick change, comparing each measured angle with the target four ticks earlier. Only the common prefix counts if an episode ends early.

| Matched stress test | ≥1× | ≥2× | Smallest ratio | Limiting joint | Training vs latest at that joint |
|---|---:|---:|---:|---|---:|
| Episode bias | 20/20 | 20/20 | 2.211× | Sort right shoulder lift | 9.18° vs 4.15° |
| Tracking error | 20/20 | 19/20 | 1.992× | Sort right shoulder lift | 13.28° vs 6.67° |
| Change in error per tick | 20/20 | 0/20 | 1.082× | Lift right shoulder pan | 1.60° vs 1.48° |

Across timing offsets of one to six ticks, 120/120 tracking checks reached 1×. For changes in one-second median error, 20/20 reached 1×.

**How serious were the extremes?** The same commands can lead to different contacts in the two simulators. I replayed the outlying episodes in the latest simulator and checked every physics step. A joint reading counts once if its error lies beyond the signed training extremes for its task, arm and joint. Contact counts when the simulator detects a normal impulse above its load threshold during that command.

| Stress rounds | ≥1× P95 | ≥2× P95 | Replays outside tracking bounds | Joint readings outside | With contact | Between arms |
|---|---:|---:|---:|---:|---:|---:|
| [2–9](DAgger-extremes-r9.csv) | 60/60 | 39/60 | 5/960 | 130/4,989,080 | 130 | [129](DAgger-contacts-r9.csv) |
| [2–13](DAgger-extremes-r13.csv) | 60/60 | 39/60 | 5/1,440 | 129/7,071,705 | 129 | [123](DAgger-contacts-r13.csv) |

The largest excess through round 9 came from Sort seed 100496025 in round 2. The left wrist flex error peaked at +26.49° against a signed range of -15.20° to +12.26°. It stayed outside that range for 79 consecutive readings (2.63 s). The grippers pressed against each other throughout that interval.

**On-policy check** · Replaying round 9’s recorded actions and verifying the joint readings showed arm-to-arm contact in 3/9 Sort trials, including 1/5 failures. The matched stress sequences above came from collection in the original simulator and were replayed without policy feedback. A stress outlier alone cannot establish why a test failed. [Contact by start](DAgger-sort-contacts.csv)

**Sustained contact in Sort** · Among 42 repeated Sort attempts including initialization, the longest run of consecutive steps with arm-to-arm contact occurred in round 12, start 36. The arms touched during 1293/1350 commands, including 1271 consecutive commands (42.4 s). Joint and slew limits alone did not prevent this contact.

**How sensitive is this to the sampled episodes?** I drew 1,000 bootstrap samples, resampling complete trajectories in pairs within each round and task. All 60 comparisons reached 1× in 1,000 samples. The middle 95% of the smallest ratios ran from 1.067× to 1.093×. This check is limited to the collected command distribution and frozen checkpoints. [Resampling by joint](DAgger-resampling.csv)

**Closed-loop comparison** · The latest round’s training rollouts covered 43/45 checks in the stress group and 41/45 across all conditions against the trained checkpoint on the 11 repeated starts. This comparison pools the two Sort arms and includes changes in the policy’s commands and the scenes it visits. [Every round](DAgger-physical-coverage.md)

**How much did early Lift success affect the comparison?** In round 8, the 95th percentile of the shoulder lift joint’s change in tracking error was 0.79× the latest simulator's value. Matching the duration of each training and test pair brought it to 0.87× (3.22° vs 3.70° per step). [Duration check](DAgger-lift-duration.csv)

**How much comes from different commands?** I replayed each of the five frozen Lift sequences from the latest simulator under the 40 stress settings from the same round. Each ratio compares the stress group’s 95th percentile with the latest simulator’s. Closed-loop columns use the original collection rollouts. Replay columns keep pairs with identical commands for all five arm joints. The shoulder measure is change in tracking error per tick. The elbow measure is tracking error. Ratios below 1× flag a shortfall.

The replay pairs are repeated measurements of five trajectories. Starting angles can differ after settling, jaw limits can clip the opening, and scenes differ. Each round links to the angles, command clipping and first-second breakdown.

| Round | Matched pairs | Trajectories | Shoulder closed-loop | Shoulder replay | Elbow closed-loop | Elbow replay |
|---:|---:|---:|---:|---:|---:|---:|
| [7](DAgger-replay-lift-07.csv) | 200/200 | 5/5 | 0.96× | 1.10× | 2.91× | 3.02× |
| [8](DAgger-replay-lift-08.csv) | 200/200 | 5/5 | 0.79× | 0.97× | 1.98× | 2.11× |
| [9](DAgger-replay-lift-09.csv) | 200/200 | 5/5 | 1.52× | 1.61× | 3.21× | 3.46× |
| [10](DAgger-replay-lift-10.csv) | 200/200 | 5/5 | 1.14× | 1.26× | 2.94× | 3.04× |
| [11](DAgger-replay-lift-11.csv) | 200/200 | 5/5 | 0.93× | 1.09× | 0.91× | 0.97× |
| [12](DAgger-replay-lift-12.csv) | 200/200 | 5/5 | 0.97× | 1.06× | 0.95× | 1.01× |
| [13](DAgger-replay-lift-13.csv) | 200/200 | 5/5 | 0.95× | 1.08× | 1.13× | 1.25× |

Separating decreasing, steady and increasing commands, the 1st–99th percentile interval covered the latest simulator in 60/60 groups with enough data. [Motion details](DAgger-motion-coverage.csv)

**Why the 2× margin varies** · When the last nine commands for a joint spanned at most 1°, changes in tracking error reached 1× in 20/20 groups and 2× in 15/20. During larger movements, the figures were 20/20 and 0/20. A change in tracking error includes the commanded movement and the motor’s response, so it cannot be interpreted as random noise alone. [Breakdown by command variation](DAgger-command-variation.csv)

**What the model actually saw.** Each arm’s command history at a test decision was compared with the windows selected for training up to that round, including partially filled histories after reset. The check compares individual joint features. It counts a history once if any value exceeded the training extremes by more than 0.001°.

Across the trained checkpoints, **24,199/24,327** nonempty arm histories (99.47%) stayed within those bounds. Excursions involved the issued angle in 78 histories, next-step tracking error in 0, commanded movement in 0 and measured movement in 78. These counts can overlap. At replans from one second onward, 0/23,417 histories had any exception. [Breakdown](DAgger-GRU-bounds.csv) · [Exceptions](DAgger-GRU-exceptions.csv)


**Whole command histories.** In round 13, 1,719 of 1,719 full arm histories (100.0%) on the repeated starts were as close to an example in training as the closest 95% of training probes. The largest count outside that distance was 0 for Lift right on start 0.

I compared the actual 16-step history features at each replan after the history filled. For each arm and task, four blocks per round formed a reference set. The fifth defined the 95th percentile of nearest-neighbor distances, using RMS difference over 320 scaled inputs. The split applies only to this analysis. The policy trained on all five blocks. A distant history can reflect a different action sequence or pose as well as a different motor response. [Distances by start](DAgger-history-coverage-r13.csv)
Tracking uses the feedback available to the policy, mapped back to joint degrees. As a cross-check, I regenerated and subtracted the exact additive sensor jitter from the original simulator’s readings. The matched stress replays still covered 60/60 checks at 1× and 39/60 at 2×. The smallest ratio was 1.054×. [Without sensor jitter](DAgger-without-sensor-noise.csv)

**How often does training see this range?** I also replayed all 600 round 4 base episodes in the latest simulator, comparing 357,088 ticks of matched commands. Each row compares the same commands and starting joint angles in both simulators. The pooled row follows the actual 30% clean, 50% moderate and 20% stress split by episode.

| Added motor conditions | Episodes | 95th percentile covered | Reached 2× | Full signed range covered | Smallest ratio |
|---|---:|---:|---:|---:|---:|
| Clean | 180 | 32/60 | 4/60 | 33/60 | 0.15× |
| Moderate | 300 | 57/60 | 25/60 | 56/60 | 0.98× |
| Stress | 120 | 60/60 | 39/60 | 58/60 | 1.06× |
| Pooled | 600 | 60/60 | 28/60 | 55/60 | 1.04× |

The smallest pooled ratio was for sort left shoulder pan change per tick. Each episode contributes one median bias per joint. Longer runs contribute more samples to tracking error and change per tick. A large stress range can coexist with smaller errors in typical training. [Round 4 by condition and joint](DAgger-mixture-r4.csv)

The best timing alignment fell inside the sampled training range in 8,618 of 8,619 matched joint traces. In 20/20 task–arm–joint groups the training range included the latest simulator’s 5th to 95th percentiles. The alignment minimizes residual variance after a shift of 1–12 ticks. It includes inertia, control and any command queue. Only trials with a command span of at least 10° between the 5th and 95th percentiles count. [Timing](DAgger-timing.csv)

**What fell outside the training range in actual tests?** I compared each round’s 11 tests with all the rollouts collected up to that checkpoint, separately by task, arm and joint. These are the observed signed minima and maxima across all three motor conditions. The bounds include rare and failed movements. They describe which individual values occurred, without testing how often they occurred together or how many of those steps entered gradient updates.

| Measured value | Outside the training range | Trials with any exception |
|---|---:|---:|
| Median bias per trial | 1/910 | 1/143 |
| Tracking error per tick | 0/609,285 | 0/143 |
| Change in error per tick | 0/608,375 | 0/143 |
| Timing alignment per moving joint | 0/767 | 0/143 |

On Stack, shoulder pan aligned at 4–6 ticks in 37 qualifying tests. The full first round of collection spanned 1–8 ticks on this joint. The paired stress test uses a smaller subset of rollouts and different commands. [Limits and results by trial](DAgger-test-ranges.csv)

**Combined motion at the gripper.** On the matched stress replays, training covered the 95th percentile of grasp-centre displacement in 16/16 checks. The smallest ratio was 1.227× for Sort right during closing, one tick after the command (57.7 vs 47.0 mm).

This measures distance between the positions implied by the measured and commanded joint angles. It uses the same nominal arm geometry on both sides, independent of where the cube is. Each arm is checked at one and four ticks, both overall and around closing commands. A drop greater than one opening percentage point marks a closing command and the following five ticks. [Grasp tracking](DAgger-grasp-tracking.csv)

Gripper error reached the latest simulator’s 95th percentile in 6/8 comparisons across four task–arm pairs at one and four ticks. The largest 95th-percentile opening difference on paired observations was 8.3 percentage points (Stack, right). Gripper contact depends on object motion. Jaw data

Across 2,600 overhead views per task through round 13, the worst coverage of sampled rays was 100.0% at tested heights of 15–100 mm and 88.2% at 150 mm. This checks each pixel’s projection on a horizontal plane independently. [Camera checks](DAgger-overhead.csv)

From round 3 onward the training draws covered 60/60 mount, wrist and joint-zero coordinates separately. These are marginal ranges. They do not establish that complete configurations or RGB images match.

Default simulator starts inside the sampled arm-angle ranges after round 3 — Lift 8/8 · Stack 8/8 · Sort 8/8.

Recorded TA starts inside the sampled arm-angle ranges after round 3 — Lift 38/50 · Stack 47/100 · Sort 20/100.

A reset counts only if every arm joint lies within its sampled interval. Training uses the initial command queue values, clipped to each simulated joint’s physical limits. The [reset audit](DAgger-reset-coverage.csv) also lists the same angles after reversing encoder calibration, jaw openings and cube coordinates.

**Mechanical limits** · After aligning joint zeros, 160/250 recorded starts exceed the original simulator’s arm travel by up to 4.60°. That limits the starts that randomization alone can reproduce. Across all repeated tests, 307 of 78,289 observations exceeded the old limits by more than 1°. After the first second of each trial, that count was 0 of 73,669. [Joint travel by trial](DAgger-joint-travel.csv)

The original physics and immediate gripper control were retained. Servo gains, contact forces, object motion, camera appearance and rare starting poses can differ even when ordinary tracking errors are covered.

## Using the selected checkpoint

Load the `model` state from Round 9 into the [history-enabled policy](../trainer/src/so101/policy/multitask.py). The [evaluation code](../archive/parent/scripts/validate_physical.py) shows the full input and output path. Keep the binary gripper, joint bounds, zero offsets and per-step limits. Raw decoder outputs can exceed physical limits.

Reset history at the start of each episode. Every 30 Hz tick, pair the last target actually issued after limiting with the new measured position. Transform both into the same policy coordinates with the wrapper offset. Keep 16 pairs for the five arm joints and the validity flag. Plan every five ticks. The tests used one actor with no external correction.

[Run design](DAgger-motor-adaptation.md) · [Draw audit](DAgger-training-audit.csv) · [Episode results](DAgger-episodes.csv) · [Per-round tracking](DAgger-physical-coverage.md) · [Matched inputs](DAgger-identical-commands.md) · [Reset ranges](DAgger-reset-coverage.csv) · [Camera checks](DAgger-overhead.csv) · Reports · Source snapshots

Selected checkpoint SHA-256 `a2c90bffc57636b9a7c8c7f8c7f5cc9bdb9efde073f3fd0d08aa655b3bc73994`
