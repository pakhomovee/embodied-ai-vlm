# Home Copy wrist timing

Policies that run on the latest available camera frame can opt into the pilot's wrist timing. This works with [REFINED](home-copy-refined.md) or [PHOTOMETRIC](home-copy-optics.md) and requires rendering. Motor commands still go straight to the existing servo model.

```python
from so101.simulator.home_copy import HomeCopy, PHOTOMETRIC

sim = HomeCopy(config=PHOTOMETRIC, timed_wrist=True)
sim.step(ticks=13)                         # warm up while holding the initial command
obs = sim.observe()
rgb = obs["wrist"]                         # RGB uint8
age_s = obs["t"] - obs["wrist_t"]
sim.step(ticks=8)
image, exposure_s = sim.read_wrist()       # skip the phone render
```

The stream captures at tick zero and every 8 ticks after that (30 Hz). The calibrated 52.7 ms center offset rounds to 13 physics ticks at 240 Hz, or 54.17 ms. Between deliveries, the last available image is 13–20 ticks old. The stream holds separate copies, so modifying an observation cannot change the next one. During warmup, both the image and its timestamp are `None`. Repositioning with `place_arm` clears the stream and restarts warmup. Timestamps use simulation time.

The phone and joint state remain current. `render("wrist")` always shows the current scene for inspection. With timing disabled, `observe()` keeps its original keys and immediate behavior. Timed mode uses one sample per frame and renders during stepping, including multi-tick steps. This costs GPU time even if the controller skips observations.

## Checking the delay independently of cube tracking

Run `python -m scripts.home_copy_timing` with the [pilot files](home-copy-dynamics.md) available. Reports go to `output/home-copy-sim/timing-*.json`. This check needs no Vulkan image rendering.

We track high-contrast, low-color corners in consecutive real wrist frames, away from the fingers. We reject unreliable forward/backward matches. For each track, intersect the first pixel's ray with the table and project that point into the next simulated camera. The arm starts at the first encoder reading and receives the recorded motor targets. Subsequent encoders and cube tracks are excluded from the prediction. The same feature pairs must have feasible depths for every delay from 0 to 100 ms.

The table gives median endpoint error in pixels on tracks that move more than 5 px per frame. Both columns use the recorded frame receipt times. The delayed column subtracts the same 13 ticks on each take. The final column separately minimizes mean endpoint error capped at 18 px per feature. It is a diagnostic only.

| Take | Fast tracks | Current | Delayed | Best delay, ticks |
| --- | ---: | ---: | ---: | ---: |
| Free motion | 3,006 | 1.97 | 1.45 | 13 |
| Red | 1,346 | 2.50 | 1.63 | 15 |
| Green | 738 | 3.56 | 2.76 | 12 |
| Green retry | 1,104 | 3.09 | 2.24 | 12 |
| Yellow | 644 | 4.44 | 3.37 | 13 |
| Blue | 896 | 4.17 | 2.97 | 12 |
| Mean of take medians | | 3.29 | 2.40 | |

The six takes contain 6,343 wrist frames at 29.99–30.02 Hz. The fast subset has 7,734 tracks across 1,811 adjacent pairs. Including static and slow features, mean take medians fall from 0.78 to 0.67 px over 44,075 tracks. The first green take increases slightly from 0.04 to 0.05 px on that broader measure.

The test isolates the timestamp offset at recorded receipts. It does not measure policy success or the phase at which a controller polls the stream. The records have host timestamps only. Lens and servo errors, moving objects, rolling shutter and off-table features all affect these estimates. The stream uses constant cadence and latency. It omits readout skew, jitter, dropped frames and policy computation time.

I also replayed each command log twice with PHOTOMETRIC, once headless and once with the timed stream enabled. The simulated joint positions and cube transforms matched exactly at every sample across all 50,746 samples, including the initial states. This checks for side effects of rendering on the dynamics under identical commands.
