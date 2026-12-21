# MT-06 home Lift trial

16 December 2026 · [Pinned ensemble](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt06-ensemble/tree/42c43b2590d47436a0a11063f2b0e8bc3e0efc51) · [TA adapter](../scripts/mt06_course_policy.py)

See [Round 30 Grasp and lift](mt06-grasp-and-lift.md) for the opt-in TA controller, offline command and simulation results.

## Select MT-06 for one home session

The first command checks the live cameras, follower feedback and a prediction.
The second opens an idle TA window labeled **MT-06 ensemble · 5 actions**.
Neither command starts a policy rollout automatically. Omit `--mt06` to use MT-01.

```sh
./"MT-01 Home Lift.command" --check --ta --corrected --mt06
./"MT-01 Home Lift.command" --run --ta --corrected --mt06
```

The [stationary trial](../runs/console-v2/home-ta-6h351cud.jsonl) verified the iPhone profile,
read the USB wrist and joint positions, and returned a prediction in 48.3 ms.
The read-only process disabled motor commands and configuration writes. It
issued zero calls to either. No hardware lift has been attempted with MT-06.
**Table contact occurred in simulation. Physical clearance remains unverified.**

## What changed

- The [home adapter](../scripts/mt01_home_ta.py) retains the shelf phone, fitted arm angles,
  calibrated Reset, TA stall tolerances and the post-send wait.
- The [MT-06 wrist projection](../scripts/mt06_wrist.py) uses the left mount from
  the project's [training branch](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/station.py#L29-L44).
  It maps the rectified home feed to the training camera with a 50° vertical
  field of view at gripper Z = −110 mm. About 96% of the projected pixels fall
  inside the sensor. A single projection plane cannot reproduce all depths
  or recover hidden surfaces. The wrist preview remains the rectified feed.
- The three released members, selector and binary jaw decoder are unchanged.
  The first published Lift evaluation seed, 9,000,000, makes Check and Run
  repeat the same member sequence. The selector draws once per five commands.
  Each member processes all four observations from the shared history. MT-01's
  learned wrist weights, feature cache and 21-action option are omitted.
- The release's calibration-independent software is downloaded under
  `runs/mt06/42c43b25`. The loader checks four SHA-256 digests before using
  the inference files. The training checkpoint is unnecessary.

## Paired simulation

The [comparison](../scripts/mt06_lift_study.py) starts at the last measured
Reset in the [12:18 session](../runs/console-v2/home-ta-lw89gfoz.jsonl#L962), using the
same seven 29 mm cube placements across variants. Each trial has 135 commands.
A lift requires opposing finger contacts and 50 mm of clearance below the cube.
These short trials do not measure the model card's three-second hold criterion.
Table contact counts any reported jaw contact with the table, including transient
contact in a successful trial.

| Policy and wrist view | Timing | Lifts | Trials with table contact |
|---|---|---:|---:|
| [MT-01 with home adapter](../runs/console-v2/mt06-lift-gVurbSIB/paired.jsonl) | Recorded | 2/7 | 0/7 |
| [MT-06 with rectified USB view](../runs/console-v2/mt06-lift-gVurbSIB/paired.jsonl) | Recorded | 0/7 | 3/7 |
| [MT-06 with MT-01 projection](../runs/console-v2/mt06-lift-gVurbSIB/paired.jsonl) | Recorded | 0/7 | 1/7 |
| [MT-06 with MT-06 projection](../runs/console-v2/mt06-lift-gVurbSIB/lens.jsonl) | Recorded | 7/7 | 1/7 |
| [MT-06 with MT-06 projection](../runs/console-v2/mt06-lift-gVurbSIB/lens-time.jsonl) | 35.5 ms warm prediction estimate | 7/7 | 1/7 |

The recorded clock used the earlier MT-01 command times and frame ages.
The alternative clock uses an estimated warm MT-06 inference cost, keeping
the TA post-send wait. The contact locations differed between clocks. They
were (283, −40) mm and (315.6, 33.1) mm, respectively.

The [stationary-pose replays](../runs/console-v2/mt06-lift-gVurbSIB/stationary.jsonl) used the fresh
encoder values and an estimated cube center of (266.6, −56.9) mm from the
largest red patch in the top image. All nine combinations of three seeds
and three timing assumptions lifted with no reported table contact. These
are repeated simulations at one inferred location. No photographs were stored.

## Reproduce the offline comparison

The model files are already installed on the home Mac. On a new checkout
with the home dependencies and original log available, download the pinned
files first. Each simulation output path must be new.

```sh
hf download StanleyYang/so101-multitask-dagger-mt06-ensemble \
  config.json gripper.py modeling_so101.py model.safetensors \
  --revision 42c43b2590d47436a0a11063f2b0e8bc3e0efc51 --local-dir runs/mt06/42c43b25
export PYTHONPATH="$PWD/src:$PWD"
scripts/h0/.venv/bin/python -m scripts.mt06_lift_study \
  runs/console-v2/home-ta-lw89gfoz.jsonl runs/mt06/paired.jsonl
```

## Round 30 optional Lift close experiment

See the [four-run diagnosis and paired grip replays](mt06-round30-diagnosis.md) for the hardware results and recommended fixes.

The [Round 30 launcher](../MT-06%20Round%2030%20TA%20Console.command) selects
[dcf21e07](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt06-ensemble/tree/dcf21e070aa03b43744bb92b6204ea087ad6f6b2).
It uses the original decoder by default. On this Mac the inference files are in
`runs/mt06/dcf21e07`. The Round 20 results above predate this experiment.

```sh
./"MT-06 Round 30 TA Console.command" --finish-close --check
./"MT-06 Round 30 TA Console.command" --finish-close
```

The first invocation performs a stationary check of inputs and the initial prediction.
The second opens an idle GUI. The title must include **Finish close to 17%**.
Only fitted home Lift uses the override. Omit the flag for the original behavior.

A positive close decision during the approach completes one target ramp across plan
boundaries. From 46% the requested openings are 43, 40, 37, 34, 31, 28, 25 and 17%
of calibrated travel. Even a single positive decision can suppress up to seven
subsequent open decisions. It does not wait for measured travel to reach 17%.
The following step resumes normal opening or grip regulation. The next prediction
receives the effective close bit. Resetting the policy clears the ramp. The ensemble
log records `finish_close`, plan logits remain raw and `command_sent` records the
actual target. Stop and camera checks remain in the console loop.

This experiment can close on a false positive and can release immediately after
the ramp. It does not resolve the table contact seen in simulation. The [offline
stress test](../runs/mt06/23eikdnn/ramp.py) substitutes recorded close decisions
while recomputing arm motion from simulated observations. It does not reproduce
the original hardware trajectory or establish physical clearance.
