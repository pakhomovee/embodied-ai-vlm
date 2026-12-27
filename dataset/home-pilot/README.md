# Home Copy pilot recordings

Six SO-101 teleoperation takes cover five demos on 27 December 2026. A separate leader controlled one follower. Both green attempts are included so that replay can distinguish a miss from a successful placement. Outcomes are operator labels. The white tape in the recordings was a temporary placement guide and is absent from the current simulator.

| Take | Task | Outcome | Seconds | Commands | Cameras |
|---|---|---|---:|---:|---|
| [1](01-20261227-130504-814072/) | Free motion | success | 45.1 | 1,130 | [Phone](01-20261227-130504-814072/phone.mp4) · [Wrist](01-20261227-130504-814072/wrist.mp4) |
| [2](02-20261227-130800-611748/) | Red, left outer | success | 45.1 | 1,129 | [Phone](02-20261227-130800-611748/phone.mp4) · [Wrist](02-20261227-130800-611748/wrist.mp4) |
| [3a](03-20261227-131037-205303/) | Green, right inner | failure | 31.2 | 785 | [Phone](03-20261227-131037-205303/phone.mp4) · [Wrist](03-20261227-131037-205303/wrist.mp4) |
| [3b](03-20261227-131138-551841/) | Green, right inner | success | 29.7 | 750 | [Phone](03-20261227-131138-551841/phone.mp4) · [Wrist](03-20261227-131138-551841/wrist.mp4) |
| [4](04-20261227-131407-399625/) | Yellow, left inner | success | 29.5 | 741 | [Phone](04-20261227-131407-399625/phone.mp4) · [Wrist](04-20261227-131407-399625/wrist.mp4) |
| [5](05-20261227-131618-222769/) | Blue, right outer | success | 30.8 | 773 | [Phone](05-20261227-131618-222769/phone.mp4) · [Wrist](05-20261227-131618-222769/wrist.mp4) |

## Replay

From the repository root, follow the [simulator setup and validation guide](../../wiki/home-copy-simulator.md) and run the following commands. Omit the take number to replay all six.

```sh
uv run --locked python -m scripts.home_copy_replay 5
uv run --locked python -m scripts.home_copy_replay
uv run --locked python -m scripts.home_copy_movie 5
```

The movie command requires FFmpeg. Outputs go to `output/home-copy-sim/`. Replay is offline. The published files are ordinary Git objects. To check the 36 data files, run `shasum -a 256 -c SHA256SUMS` from this directory.

## File format

- `phone.mp4` and `wrist.mp4` are silent H.264 recordings at 1280 × 720 and 640 × 480. The initial overhead calibration image is `initial.png`.
- `frames.jsonl` maps each camera's zero-based frame number to host receipt time `t` in seconds from the start. Match streams using timestamps. Frame indices can differ and exposure synchronization is unknown.
- `episode.json` contains the scene layout, camera registration, trial, calibration, initial joint references, operator outcome and stream counts.
- `controls.jsonl` contains timestamped control events. Use `command_sent.target` for the actual follower commands and `measured.joints.right_arm` for feedback. The first five values are shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll in degrees. The last value is jaw opening in percent. Preserve command timing and the original console's clipped targets.

The camera files, images, episode metadata and frame logs are unchanged. Only the opening control event was sanitized in each take. The policy path is repository-relative and the USB port identifier is redacted.

There are 5,308 sends, 6,342 phone frames and 6,343 wrist frames. For grouped evaluation, keep both green takes in one fold. The shipped drive model excluded blue from coefficient fitting. Blue has been inspected during development.
