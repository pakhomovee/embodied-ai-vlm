# Phase 2 · Camera timing for policy observations

Lift, Stack and Sort now support the December 17 TA session clock. Choose **ta_recorded** to reproduce a particular run or **ta_statistical** to exercise a policy across many seeds. The default **synchronized** keeps earlier experiments reproducible. These settings affect observations from reset and step. Rendering a scene directly for geometric review bypasses the buffers.

```python
from so101.config import compose_run
from so101.simulator.sort_env import SortEnv

env = SortEnv(compose_run("sort_env", [
    "setup=station_8490", "+geometry@setup=sort",
    "camera_timing.profile=ta_recorded", "camera_timing.run=16",
]))
try:
    obs, info = env.reset(seed=16)
    print(info["camera_timing"])
finally:
    env.close()
```

For randomized timing replace both timing arguments with `"camera_timing.profile=ta_statistical"`. Keep image capture enabled and nominal control at 30 Hz. No change to lens, mount, placement or image processing is required. A change in the overhead viewpoint can change the pixels of a scene independently of its update schedule.

## What the simulator replays

- The exporter checks the archive digest and reconstructs host availability from each log time minus reported age. Estimates within 1 ms are grouped per stream. The representative time is the median capped at the first sighting. A later freshness check can reveal a new frame but cannot change a pending action. Only arrivals visible in the logs are recoverable.
- Each observation uses the most recent image available at its input poll. The subsequent joint measurement sets the observation time. Actions take effect on the recorded arm write schedule. Time is virtual, independent of how fast the policy runs on this computer. The scheduled write times in the returned observation describe the **next** action. The episode ends at the final observation with `timing_exhausted` unless another stopping condition applies first. N observations permit N−1 transitions. Omit the run number to select the longest trace for the task. Sort uses runs 16 and 17.
- Inspect `info["camera_timing"]["views"]` for selected frame IDs, reuse flags, availability, age at measurement and render tick. IDs count selected frames within a stream. The first joint measurement is time zero. Earlier arrivals use the reset scene. Each selected image is rendered once from the last available physics tick and held across repeats. At 240 Hz this adds at most 4.17 ms of state lag after reset. The median for Sort was 2.07 ms. Metadata keeps microsecond units separate from tick quantization.
- The statistical profile samples contiguous blocks of 120 steps by default, keeping camera streams, measurement and write times together. It carries frames across joins and rejects stale joins. The optional stress_test profile drops more updates subject to the 400 ms freshness limit. demo_estimated samples near-equality flags from decoded training videos at nominal 30 Hz. Treat it as a sensitivity check because compression and still scenes can change pixel similarity.
- The logs contain neither sensor exposures nor policy RGB arrays. The default `camera_timing.exposure_lead_ms=0` uses availability as a proxy for exposure. A positive value renders from an earlier state while preserving host frame selection. This assumption needs a sensitivity study for fast motions. Logged successful observations also cannot predict camera outages or the inference latency of a different policy.

## Verification

Across 10,038 observations in 17 runs the per-command log audit and scheduler agreed on every update and repeat. Maximum absolute difference in reconstructed availability was 0.202 ms or less. This measures consistency of two reconstructions of the same logs. Lift and Stack recorded the right wrist only. The table covers the 2,006 Sort observations with all three streams. Each camera has 2,004 within-run transitions.

| Stream | Log reuse | Replay reuse | Held-out statistical reuse | Median age, log → replay (ms) | 95th percentile age, log → replay (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top | 65.62% | 65.62% | 65.69% | 50.22 → 50.23 | 94.98 → 94.95 |
| Left wrist | 44.41% | 44.41% | 44.52% | 32.87 → 32.88 | 81.93 → 81.96 |
| Right wrist | 44.56% | 44.56% | 44.65% | 32.88 → 32.91 | 82.02 → 82.02 |

Median absolute top-to-wrist time differences were 27.60 → 27.61 ms on the left and 29.90 → 29.85 ms on the right. Complete GPU replays of both Sort runs used archived targets in a seeded simulation. All 1,315 top, 890 left and 893 right expected repeats were byte-identical in the raw simulator RGB arrays. One distinct top arrival in run 17 shared the initial physics tick and produced identical pixels.

For each held-out run we sampled 32 schedules of matching length from the other runs of the same task. Sort's pooled per-camera differences were under 0.12 percentage points. Simultaneous reuse of all three streams showed more variation. Run 16 had 15.55% observed versus 18.78% sampled and run 17 had 19.24% versus 15.89%. With only two Sort runs, use both recorded schedules for evaluating sensitivity to these differences.

## Reproduce

From the repository root with the project environment active, the following commands regenerate the schedules and comparison. Only the compact timing arrays are needed for simulation. The checks read the original archive from Downloads. The last command requires a working SAPIEN GPU renderer.

```sh
python -m scripts.export_camera_timing ~/Downloads/ta-session-20261217.zip
python -m scripts.verify_camera_timing
python -m scripts.check_camera_buffers
```

Open `runs/camera-timing/index.html` to inspect each observation. Preview images show the first 36 simulated observations of each Sort run. Keep the adjacent JPEG files with the page. See [per-task and per-run metrics](../../experiments/records/camera-diagnostic/timing-validation.json) and [GPU counts](../../experiments/records/camera-diagnostic/timing-gpu.json). Quantile pairs in the metrics are median and 95th percentile.
