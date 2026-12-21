# December 17 TA session after accounting for checkerboard movement

[Four placements](../../runs/diagnostic/session/placements.jpg) · [Numeric results](../../experiments/records/camera-diagnostic/session.json) · [Frame timing per command](../../runs/diagnostic/session/timing.csv) · [Audit script](../../scripts/ta_session_audit.py)

The complete archive changes the [earlier single-pose interpretation](diagnostic-replay.md). The initial right-wrist fit absorbed an error in the assumed location of the sheet. It remains a useful illustration of a single pose. It should not be used as a physical mounting calibration.

## Locate the sheet before matching wrist corners

The archive passed its ZIP integrity check. I examined 27 front images including 19 indexed captures, accepting 13 paired right-wrist observations and two additional board-only references. The other images failed tape alignment or full-grid detection. The top images for each accepted capture were aligned to the same 16:39:58 reference using the visible middle and left tape pattern. This allows small camera shifts without imposing square cells on the tape. Correlation exceeded 0.998 for the 13 pairs. I projected the table through the saved console lens model, independently detected and oriented the 9 × 6 grid in each image, checked the far white margin, then fit translation and yaw at the measured 21.12 mm pitch. At least 52 of 54 corners agreed within 1.5 mm in each pair.

Times are Shanghai local time. Coordinates are the **center of the printed grid** in mm, measured from the nominal near-right table corner. X points away from the followers, Y toward the left. Positive yaw turns X toward Y. Values are representative captures, with rounded coordinates.

| Time | Paired images | X | Y | Yaw | Shift from preceding placement |
|---|---:|---:|---:|---:|---:|
| 16:36:09 | 1 | 260.9 | 123.2 | +0.37° | — |
| 16:36:45–49 | 4 | 264.9 | 127.2 | +1.79° | 5.7 mm |
| 16:39:58–16:40:00 | 2 | 256.5 | 118.9 | −1.73° | 11.9 mm |
| 16:40:23–16:44:18 | 6 | 258.8 | 117.9 | −1.45° | 2.5 mm |

The absolute origin inherits the console's tape registration, whose maximum square discrepancy was 4.86 mm. Individual board fits have median internal errors of 0.26–0.40 mm. Relative movement is much better supported than absolute coordinates. The final placement stayed within 0.2 mm of its first measured center. The snapshots cannot establish when or why a change occurred between frames.

## Right wrist

The earlier checker.json used the 16:39:58 sheet placement for the 16:44:18 wrist frame. At the corrected location its old 3.27 px median reprojection error becomes 14.90 px. Refitting on that single frame recovers 3.61 px but incurs 41–56 px at earlier postures. This is why the previous low error should not be interpreted as physical accuracy.

Five representative observations contribute 43 partial grid corners. Corner IDs use checker polarity and the existing wrist pose prior. The lens fit assumes a centered principal point, square pixels, a single radial coefficient and a free camera pose for each observation. It estimates f = 1,200.5 px and k1 = −0.495, with 1.09 px pooled RMS. Excluding one of three similar-posture groups at a time gives f = 1,198.6–1,202.5 px. These values depend on the assumed lens model and partial corner matches.

| Representative time | Old lens, refit pose RMS px | Group-excluded lens, refit pose RMS px | Group-excluded rigid mount, median px |
|---|---:|---:|---:|
| 16:36:09 | 2.58 | 0.98 | 46.7 |
| 16:36:45 | 2.15 | 1.53 | 43.5 |
| 16:39:58 | 0.60 | 0.46 | 25.7 |
| 16:40:23 | 2.24 | 1.04 | 53.1 |
| 16:44:18 | 2.33 | 0.99 | 53.7 |

The first two columns fit the pose to the same image. Only the last column predicts the excluded posture using the recorded joints and a single transform learned on other groups. It uses the existing Sort arm model and fixed joint offsets. The large remaining error could reflect joint calibration, arm flex, backlash, grid ID ambiguity, timing or the camera transform. These data do not uniquely identify the cause. The left wrist lacks a visible checker. Both timed-out scans stopped at stage zero. The candidate parameters are diagnostic only. No policy or simulation defaults changed.

## Timing

I joined all 12,044 arm commands from 17 runs with their preceding measurement and input camera-age event in the JSONL logs. The age sample taken after policy inference is excluded. The exported times are seconds relative to the first commanded measurement for each run and arm. Negative arrival times are possible. Timestamps represent host frame availability after camera read. Exposure and internal buffering delay remain unknown.

| Stream | Top age median / p95 ms | Wrist age median / p95 ms | Absolute top–wrist difference median / p95 ms |
|---|---:|---:|---:|
| Lift right | 50.5 / 96.8 | 31.5 / 81.6 | 29.7 / 77.6 |
| Stack right | 48.8 / 95.1 | 31.4 / 80.7 | 28.3 / 75.8 |
| Sort right | 50.2 / 95.0 | 32.9 / 82.0 | 29.9 / 73.8 |
| Sort left | 50.2 / 95.0 | 32.9 / 81.9 | 27.6 / 74.1 |

In Sort, approximately 66% of successive top and 44–45% of successive wrist inputs had inferred arrival times within 1 ms of the previous input, consistent with repeated frames. Future policy replay should sample each camera on its own arrival schedule, retaining the previous image between arrivals. This archive contains no run video. These are measurements of this session only and cannot establish the offset of earlier demonstration videos or determine task success.

To reproduce locally with the original archive, run the following from the repository root.

```sh
.venv/bin/python -m scripts.ta_session_audit ~/Downloads/ta-session-20261217.zip
.venv/bin/python -m unittest tests.test_ta_session_audit tests.test_diagnostic_replay
```
