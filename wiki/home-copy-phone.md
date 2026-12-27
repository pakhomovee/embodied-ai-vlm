# Home Copy overhead camera

Use `PILOT` for the free-motion phone calibration, [wrist lighting](home-copy-optics.md) and [refined physics](home-copy-refined.md). The command interface and default profile are unchanged. Use `--pilot` in the replay, movie and simulator scripts for the updated projection.

```python
from so101.simulator.home_copy import HomeCopy, PILOT

sim = HomeCopy(config=PILOT, timed_phone=True, timed_wrist=True)
sim.step(ticks=13)
obs = sim.observe()
assert obs["phone"].shape == (720, 1280, 3)
assert obs["wrist"].shape == (480, 640, 3)
age_s = obs["t"] - obs["phone_t"]
```

Both timing flags default to false. The CLI profile alone keeps immediate rendering. With timing enabled each simulated camera captures at tick zero and every eight ticks. Both delays round to 13 ticks at 240 Hz. Until the first delivery, images and their timestamps are `None`. The image age ranges from 13 to 20 ticks, depending on when the policy polls. Repositioning with `place_arm` restarts warmup. Joint observations remain current. See [wrist timing](home-copy-timing.md) for a separate optical flow check.

Use `observe()` for policy input. It masks the reference build on the phone image by default. For debugging, `read_phone()` returns a private copy of the unmasked image and its exposure time. Calling `render("phone")` bypasses the stream. The two simulated cameras start together. Their phase, jitter and exposure times on the real rig are unknown.

## Calibration and verification

A flat table alone does not constrain the projection of objects high above it very well. Eight rectangular cutouts on the lower arm provide a moving, elevated reference. The audit locates this pattern in the real phone images using local contrast, a broad search around the old projection and a unique match for every cutout. It compares the observed pattern center to the projected CAD center at each frame. It excludes missing patterns and frames outside the common time window for both projections.

The simulator receives the initial joint vector and the recorded follower commands. For fitting, 256 evenly spaced matches from the free-motion recording constrain four shared parameters. The focal length went from 775 to 824.35 pixels, the principal point to (646.44, 392.37) pixels, and the estimated delay from exposure to host receipt is 52.77 ms. Each take uses its own static table marks for camera pose. The initial and final cube measurements retain their previous registration so that changing the renderer cannot change the replay benchmark.

The table reports errors in pixels at the nearest physics tick to each receipt, with and without the 13-tick offset. The first four scores are medians. The last two show the 95th percentile. The mean weights each pickup equally and excludes free motion.

| Take | Matched / total | Original | Delay only | Projection only | Both | Original p95 | Both p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Free motion, fit | 1,318 / 1,352 | 19.52 | 19.83 | 2.72 | 1.75 | 31.16 | 4.50 |
| Red | 1,225 / 1,351 | 14.81 | 14.82 | 5.42 | 5.32 | 27.10 | 6.98 |
| Green | 825 / 937 | 20.44 | 21.03 | 2.35 | 2.01 | 28.51 | 3.31 |
| Green retry | 791 / 892 | 22.38 | 22.44 | 2.56 | 2.10 | 30.95 | 4.92 |
| Yellow | 851 / 886 | 14.13 | 14.70 | 3.32 | 3.27 | 23.67 | 5.48 |
| Blue | 854 / 924 | 22.84 | 22.98 | 2.49 | 1.73 | 31.05 | 4.63 |
| Five pickup mean | 4,546 / 4,990 | 18.92 | 19.19 | 3.23 | 2.89 | 28.25 | 5.06 |

Projection explains most of the improvement. The offset primarily reduces large errors in motion. This estimates geometric error at the observed receipt times. It does not test the polling phase of a controller. The rig is shared across recordings and detections can favor clear views. Camera distortion, arm mounting and mesh errors can bias the estimated parameters. These scores alone cannot establish grasp accuracy, absolute position in millimeters or policy success.

A separate check replayed all six recordings with both timed streams rendering, then compared against the same commands under `PHOTOMETRIC` without rendering. All 50,746 sampled joint vectors and every available cube transform matched exactly. The first image arrived after 13 ticks, with a fresh pair every eight ticks. This checks that rendering does not change simulated dynamics or simulated time. It increases elapsed wall-clock time.

## Reproduce

Use the [pilot recordings](home-copy-dynamics.md) and run from the repository root. The geometry audit needs no GPU. Re-fitting needs SciPy and writes a candidate file without changing the shipped configuration.

```sh
python -m scripts.home_copy_phone
python -m scripts.home_copy_phone --fit
python -m scripts.home_copy_replay --pilot 5
```

The audit writes `output/home-copy-sim/phone-*.json`. The optional `phone-fit.json` can be compared to [the shipped calibration](../configs/home_copy_phone.json). Rendering both streams requires Vulkan and adds two camera captures per 30 Hz interval.
