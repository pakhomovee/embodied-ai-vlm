# Home Copy wrist camera

Use `PHOTOMETRIC` for the [refined home robot](home-copy-refined.md) with calibrated wrist lighting. It accepts the same six motor targets. The default profile stays unchanged.

```python
from so101.simulator.home_copy import HomeCopy, PHOTOMETRIC

sim = HomeCopy(config=PHOTOMETRIC)
rgb = sim.render("wrist")  # RGB uint8
```

The wrist renderer takes a shadowed image and an unshadowed image from the same pose. It estimates soft shadows at two scales, adjusts exposure with a bounded scene meter and applies a shared color response and a 0.95 px point spread. Every object uses the same camera model. The runtime has no access to the recordings, object labels or intended action. Phone rendering uses the existing calibration. Rendering more than one light sample on either camera now uses a separate unshadowed light. Toggling the shadow flag on an existing light could return stale shadows on Vulkan.

## Reproduce the check

With the [pilot recordings and simulator dependencies](home-copy-dynamics.md) available, run from the repository root with Vulkan rendering enabled.

```bash
python -m scripts.home_copy_optics
python -m scripts.home_copy_movie --photometric --samples 1 4
python -m scripts.home_copy_optics --fit
```

The first command writes frame scores and summaries to `output/home-copy-sim/optics-*.json`. The second makes a paired replay. The optional third command uses SciPy to fit a candidate response under `output/home-copy-sim/`. It leaves the checked-in profile unchanged. Fit samples come from free motion, red and the first green take. The retry shares the green setup. Yellow was inspected during development. Blue was excluded from calibration, with its earlier baseline already seen.

## Paired replay

The audit samples 60 evenly spaced times from each take. For each recorded wrist frame, subtract the estimated 52.7 ms arrival delay and round to the nearest physics tick. Compare both renderers at the same time. Both use recorded commands throughout. On the laptop used for these measurements, joint positions including the passive pad and every cube pose agreed exactly at all 50,746 replay ticks.

Each entry is mean absolute RGB error on a 0–255 scale, **REFINED → PHOTOMETRIC**. The cube region is the convex hull of the visible color in the real frame alone. Small or truncated detections can be missing. A simulated miss still counts when the real cube is visible.

| Take | Full frame | Cube region | Frames with a cube mask |
|---|---:|---:|---:|
| 1 · Free motion | 26.95 → 15.14 | — | 0 |
| 2 · Red | 28.73 → 14.91 | 23.64 → 18.03 | 45 |
| 3a · Green | 31.28 → 14.39 | 31.11 → 21.42 | 41 |
| 3b · Green retry | 30.58 → 16.18 | 31.64 → 22.08 | 49 |
| 4 · Yellow | 29.35 → 16.38 | 34.32 → 22.55 | 37 |
| 5 · Blue | 33.06 → 15.14 | 35.91 → 23.54 | 45 |
| Equal weight per applicable take | **29.99 → 15.35** | **31.33 → 21.52** | **217** |

As a check on blur, the audit compares gradient strength at 0.8 and 3.5 px blur near strong edges. The average of the per-frame median ratios was 2.61 in the recordings, 2.37 with REFINED and 2.44 with PHOTOMETRIC. The ratio moved away from the measured value in both green takes.

These numbers describe this camera, workspace and lighting. Timing, geometry and [release errors](home-copy-tracking.md) also affect pixel differences. The blue cube still turns too little as the gripper opens. A smaller image error alone cannot establish that a policy transfers to the robot.

For control with delayed camera observations, see [wrist timing and video motion checks](home-copy-timing.md).
