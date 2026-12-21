# Why Round 30 missed the home Lift

16 December 2026 · [Episode summary](../runs/mt06/diagnosis/episodes.csv) · [Paired replays](../runs/mt06/diagnosis/jaw-pairs.csv) · [Offline replay code](../scripts/mt06_miss_study.py)

**The policy repeatedly predicts a close near the end of its five commands, then predicts open when it sees the next observation.** The experimental ramp completes a target sequence. It provides no hold during ascent. The arm is already following a different approach from successful simulation before any close request, so changing only the jaw leaves a second problem.

## What the real arm reported

All four runs used Round 30, revision `dcf21e07`, seed 9,000,000. The later [16:49 session](../runs/console-v2/home-ta-m6sf6q8k.jsonl) only released and reset. The summary counts raw policy decisions through the last sent command, excluding Check, unsent forecasts and the extra close commands added by the ramp.

| Run | Finish close | Commands | First close | Close → open | Same member at reversal |
|---|---|---:|---:|---:|---:|
| [16:38](../runs/console-v2/home-ta-ykn0cwnh.jsonl#L17) | Off | 199 | 65 | 4 | 2 |
| [16:41](../runs/console-v2/home-ta-23eikdnn.jsonl#L17) | Off | 403 | 59 | 9 | 3 |
| [16:47](../runs/console-v2/home-ta-i62x6pld.jsonl#L17) | On | 889 | 65 | 11 | 4 |
| [16:49](../runs/console-v2/home-ta-7agb_99m.jsonl#L17) | On | 310 | 55 | 1 | 0 |

All 25 reversals occurred between plans. The 57 positive scores were distributed **1, 4, 9, 17, 26** across slots 1 through 5. Switching members cannot explain the nine same-member reversals. These are correlated observations from four attempts. The logs contain only the selected member's five scores and red-region summaries. They cannot establish how the other members would have acted on the same real images.

On the [first approach of the latest run](../runs/mt06/7agb_99m/home-ta-7agb_99m.csv#L56), member 0's last score was +0.034. The following ten scores from members 2 and 1 were negative. The decoder sent 17% at command 62. The encoder still read 30.60% just before that send. Only 38 ms later the console sent 27% while the encoder read 28.59%. By command 66 the jaw reached its narrowest reading of 19.96% while the target was already 46%. The [previous first approach](../runs/mt06/7agb_99m/home-ta-i62x6pld.csv#L66) repeated this sequence with a 20.18% minimum. Jaw percentage measures travel. Neither contact nor a drop can be identified from these readings alone.

Both recent phone registrations passed. The wrist feed timed out later at [310 commands](../runs/console-v2/home-ta-7agb_99m.jsonl#L1637) and [889 commands](../runs/console-v2/home-ta-i62x6pld.jsonl#L4644). First-grasp wrist samples arrived within 41 ms of the reads. Receipt age excludes exposure and USB buffering. A later timeout explains the abort, while the initial miss occurred much earlier.

## What changes the result

### Keep the arm path, change the grip

Each pair uses the same recorded clock and five arm inputs. One case repeats the issued jaw targets. Its pair feeds CLOSE to the release's feedback regulator from the first positive command through the next 59 commands. This is a deliberately generous offline bound. No hold was added to the console. The trials cover two ways to reproduce arm motion (sent targets or interpolated readings with velocity references), two collision models (original or separated fixed fingertip and camera carrier) and five cube locations (initial estimate or 5 mm along either axis in either direction). The cube is upright, axis-aligned and 29 mm wide.

| First approach | Jaw behavior | Opposing contact for ≥0.5 s | Peak cube-bottom height, median | Reached 50 mm |
|---|---|---:|---:|---:|
| 16:49 | Recorded | 0/20 | 0.0 mm | 0/20 |
| 16:49 | Sustained | 20/20 | 38.6 mm | 0/20 |
| 16:47 | Recorded | 0/20 | 0.01 mm | 0/20 |
| 16:47 | Sustained | 18/20 | 48.9 mm | 7/20 |

These are sensitivity tests on two trajectories, not independent rollout success rates. Every configuration reported jaw–table contact in simulation. The published evaluation criterion also requires a three-second hold. No row establishes that criterion. Replaying a fixed path cannot model the policy replanning after it sees a successful grasp.

The [height experiment](../runs/mt06/diagnosis/height.csv) moved only the simulated base vertically at the two nominal cube locations. With a 15 mm higher virtual base and sustained closure, 6/8 variants crossed 50 mm and none touched the table. At the original height, 1/8 crossed and all eight touched. With the recorded grip, 0/8 crossed at either height. **This tests sensitivity, not a measured 15 mm calibration error.** Changing physical offsets from this sweep would be unjustified. The fitted angle model predicts a fingertip 5.7 mm below the table at step 62 in the latest run. That flags a discrepancy among the geometry, loading and reference plane.

### Let the policy choose the path

At command 36, compare modeled fingertip depth away from the table edge in millimetres. Columns use the same fitted coordinate system. The first is derived from encoders and the latter two from simulated poses.

| Run | Hardware estimate | Simulated with real targets | Simulated with policy choosing new targets |
|---|---:|---:|---:|
| 16:38 | 233.4 | 237.7 | 258.3 |
| 16:41 | 241.3 | 244.5 | 269.2 |
| 16:47 | 245.2 | 247.9 | 271.8 |
| 16:49 | 236.5 | 239.8 | 260.2 |

The [closed-loop comparison](../runs/mt06/diagnosis/loop.jsonl) uses the unmodified decoder and identical member sequences, measured starts, estimated cube positions and camera receipt ages. It reached 50 mm from all four starts at the recorded rate (about 21.7 Hz) and at synchronized 30 Hz. The two latest simulations first requested closure at steps 54 and 49 versus physical steps 65 and 55. The 30 Hz mismatch is real but does not explain the misses by itself.

- **Actuator response.** At the seven planning reads from step 6 through 36, fitting a simulated elbow delay to the first two runs selected 7/240 s, the upper edge of the tested range. On the other two, elbow RMS error dropped from 1.45° to 0.18° in recorded-target replay. This effective delay can absorb gain and load effects. In [closed loop](../runs/mt06/diagnosis/delay.jsonl), delaying the elbow alone reduced the latest step-36 depth gap from 23.7 to 6.4 mm, but all four starts still crossed 50 mm with table contact. Do not add a delay to hardware.
- **Wrist observations.** On [matched encoder histories](../runs/mt06/diagnosis/view.py) the real red centroid lay a median 9.3 px right and 3.3 px above the projected synthetic region. This uses 22 pre-close planning observations with at least 1,200 real red pixels at 192 × 144, assuming a stationary cube. Occlusion, motion, color and unknown exposure timing affect that comparison. [Moving the whole simulated wrist image](../runs/mt06/diagnosis/shift.jsonl) by 10 px right and 3 px up alone still gave three crossings in four starts. It does not establish a lens adjustment.
- **Contact model.** At the latest nominal location, replaying the sent targets with the standard collider produced 321 ms of opposing contact. Separating the fixed finger from the carrier produced zero. The logged minimum opening was about 20%, while simulation predicted 38% and 33% respectively. The simulator cannot determine whether the physical cube ever sat between the pads.

## Fix order

1. **Restore reliable observations and verify geometry.** Run the wrist stream under full inference load for a full 45-second episode with the robot stationary. Retain the stale-frame cutoff. Check the actual pad gap against a known width, fingertip clearance against an independent side reference and wrist projections at multiple approach heights.
2. **Capture the missing evidence on the next supervised evaluation.** Save the exact post-remap RGB pair, fitted state, previous effective CLOSE bit, sample time, selected member and sent target at each plan. Replay all three members on identical inputs offline. A side recording should distinguish empty closure from slip. Today's logs cannot recover those pixels.
3. **Test a bounded grasp-and-lift sequence offline.** Separate the close request, evidence of object contact, regulated hold and ascent. Require a verified capture signal before continuing the lift, preserve stop and timeout behavior, and handle an empty grasp explicitly. Evaluate opposing contact, 50 mm clearance for three seconds and no table collision. A lower close threshold or a longer unconditional squeeze could close on empty space.
4. **Update the simulation before retraining.** Match the measured shoulder, elbow and jaw response, finger collision shape, exposure ages and home camera geometry. Recheck the same held-out trajectories. If the policy still reverses, prioritize DAgger corrections at the final approach and first replan after closure. Preserve the previous applied intent and use the real five-command cadence.

## Reproduction

The [replay script](../scripts/mt06_miss_study.py) explicitly includes aborted runs, without changing how existing callers select sessions. Output files must be new. The local study also includes [clock fitting](../runs/mt06/diagnosis/lag_fit.py), [tracking](../runs/mt06/diagnosis/tracking.py), [height sensitivity](../runs/mt06/diagnosis/height.py) and [decision counts](../runs/mt06/diagnosis/summary.py).

```sh
export MT06_ROUND=30 PYTHONPATH=src:.
scripts/h0/.venv/bin/python -m scripts.mt06_miss_study \
  runs/console-v2/home-ta-7agb_99m.jsonl runs/mt06/latest-replay.csv
```

Append `--split` with a different output filename to use the separated fixed-finger collider. The extra rows with `dx=200` park the cube outside the approach and are excluded from the paired table.
