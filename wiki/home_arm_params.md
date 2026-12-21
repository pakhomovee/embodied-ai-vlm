# Home SO-101 parameters and camera checks

**15 December 2026 · Single right follower · [Full-precision measurements (JSON)](hardware/home-right.json)**

This page contains the [arm measurements](#follower), [camera calibration](#cameras) and [runnable verification code](#standalone-checker) for the home Lift and Stack setup. The code includes a full copy of the JSON so this file can travel on its own.

**Powered Lift remains paused.** The elbow failed to track upward and the forearm dropped after torque release in a separate test. The [bench observations](#what-the-bench-tests-established) explain why a valid calibration alone cannot establish reliable motion.

## Check the cameras and scene

Keep the follower off and stationary. These checks use video only. Use the regular iPhone rear camera in landscape with mirroring, Desk View, automatic reframing and effects off. Close other camera previews between checks. Run the commands from the repository root on the home Mac.

| What stayed fixed? | What to check |
|---|---|
| Phone and lens mode | Measure the tape, base and objects with the [original projection](#measure-the-scene). Leave tape-based registration off. |
| Table, tape and base | [Check a reseated phone](#check-a-reseated-phone) against the fixed scene. Inspect the crossbars independently of the rails. |
| Neither, or unknown | Establish the camera first with independent table marks and the checkerboard. A shifted phone and shifted tape can produce the same image. |

### Measure the scene

Open [Align iPhone](../Align%20iPhone.command) and press **3**, or use the following commands. The first lists video devices. The second opens the guide in tape mode and uses the table edges for registration.

```sh
.venv/bin/python scripts/align_iphone.py --list
.venv/bin/python scripts/align_iphone.py --mode Tape
```

1. **Check the raw view.** The chair edge should appear on the left. The guide rotates the view so the chair is at the bottom. Keep both long edges visible. They constrain scale and rotation but cannot detect a shift parallel to the edges. Check an independently measured point on the centerline as well.
2. **Inspect the four strips.** A is the left rail from the chair, B the right rail, C the near crossbar and D the far crossbar. With cubes removed, look for **4/4 aligned**. Pink marks an unverified section. Check for a cable, glare, shadow, gap or hidden end before changing tape. Use **Space** to hide the overlays. The original visible opening measured about **168 mm across × 162 mm deep**. Check both spans with a ruler if in doubt.
3. **Check the base separately.** Click the two rear foot corners where they meet the table. **B** clears the clicks. The overlay checks the marked footprint only. If a corner is hidden, leave the base unverified.
4. **Check the task objects.** Press **1** for Lift or **2** for Stack. Confirm that the colored outlines follow the correct cubes, with no cropped or hidden face. **3** returns to tape. **Q** quits. The guide's placement targets and green indicators belong to the [setup procedure](simulation/iphone-alignment.md). They are separate from physical measurements.

For an offline check, supply a raw landscape frame and a fresh output filename. A still can show placement errors but cannot demonstrate stream stability.

```sh
.venv/bin/python scripts/align_iphone.py --mode Tape --image front.png --out inspected.png
```

### Check a reseated phone

Only use this route if the tape has already been checked and stayed fixed. Clear the cubes first. Open [Check iPhone Position](../Check%20iPhone%20Position.command) or run the first command below. After a successful check, run the second command to inspect the registered image.

```sh
PYTHONPATH="$PWD/src:$PWD" scripts/h0/.venv/bin/python -m scripts.check_course_home
.venv/bin/python scripts/align_iphone.py --fixed-tape --mode Tape
```

The [fit](../scripts/phone_reseat.py) uses both long table edges and both rails. The [check](../scripts/check_course_home.py) requires agreement from at least one crossbar too. Inspect all four strips for coverage. A successful fit can coexist with an obscured strip end. Corrections last only for that stream. If the check fails, leave the tape in place and verify the phone against independent landmarks. A lens change or a change in perspective calls for a fresh calibration.

### Check both views together

Close the guide. With a red cube visible at the Lift position and the arm stationary, open [Check Lift Cameras](../Check%20Lift%20Cameras.command) or run this camera-only invocation without a serial port.

```sh
PYTHONPATH="$PWD/src:$PWD" scripts/h0/.venv/bin/python -m scripts.check_course_home --cameras
```

Read both counts in the output, even when the process exits successfully. Look for red on target in the front view **5/5** and visible in the wrist view **5/5**. The second count checks a red region only. Verify the fixed finger separately in the [wrist view](#wrist-camera). The [recorded pair check](../experiments/mt01-manual-check.md#course-console-on-the-home-mac) returned both counts at 5/5 with maximum host receipt skew of 31.1 ms. That observation does not establish a timing limit.

## Follower

All six Feetech STS3215s [reported](../output/mt01-wrist/manual-check/elbow-readback-01.json) model **777**, firmware **3.10**, operating mode **0** (position) and a one-tick dead zone in both directions. The home Mac read them on `/dev/cu.usbmodem5B901009721` using Feetech protocol 0 at 1,000,000 baud. A port name can change. [Read the registers](../scripts/inspect_follower.py) and match the IDs, modes, signed offsets and limits before trusting the profile.

The rows are in `right_arm` state and action order. All values after the joint name are encoder ticks. The signed offsets were already present before calibration.

| ID | Joint | Homing offset | Stored min | Stored max | Observed in the two recordings |
|---:|---|---:|---:|---:|---:|
| 1 | `shoulder_pan` | +1991 | 803 | 3500 | 803–3500 |
| 2 | `shoulder_lift` | −1124 | 875 | 3257 | 875–3257 |
| 3 | `elbow_flex` | −998 | 772 | 2969 | 772–2969 |
| 4 | `wrist_flex` | −1511 | 872 | 3206 | 872–3206 |
| 5 | `wrist_roll` | −1287 | 0 | 4095 | 1002–2572, partial motion only |
| 6 | `gripper` | +1204 | 2057 | 3400 | 2057–3400 |

Five stored intervals match the extrema of 12,554 samples. **Wrist roll had no stop sweep.** Its unchanged full-scale register values supply the coordinate midpoint. Neither interval in that row establishes mechanical travel. The elbow later read **2970** throughout [156 stationary samples](../experiments/mt01-console-v2.md#follow-up-at-1744), one tick beyond its stored maximum. Check raw readings before conversion and flag discrepancies.

The [installed profile](../output/mt01-wrist/manual-check/installed-home-right.json) matches the [independent register readback](../output/mt01-wrist/manual-check/post-calibration-readback.json) and the LeRobot cache at `~/.cache/huggingface/lerobot/calibration/robots/so_follower/home_right.json`. The [calibration record](../experiments/mt01-manual-check.md#installed-home-profile) identifies both recordings and the earlier superseded candidate.

### Encoder and policy units

Use `Present_Position` for feedback. The servo already accounts for its homing offset. Applying it again shifts every reading. For each row let `lo, hi` be the **stored** limits and `mid = (lo + hi) / 2`, preserving half ticks.

| Channel | From measured tick `t` | Inverse for an absolute target |
|---|---|---|
| IDs 1–5, degrees | `deg = (t - mid) * 360 / 4095` | `t = mid + deg * 4095 / 360` |
| ID 6, opening percent | `pct = 100 * (t - lo) / (hi - lo)` | `t = lo + (pct / 100) * (hi - lo)` |

These are the [LeRobot degree-mode units](../scripts/follower_ranges.py) verified on this arm. LeRobot truncates the final tick value for in-range targets and bounds jaw readings to the stored interval. The angle origins are register midpoints. Absolute link zeros remain unverified.

In the [physical checks](../experiments/mt01-manual-check.md#supervised-movements), increasing gripper ticks opened the jaw and decreasing wrist-flex ticks raised the wrist. Increasing elbow ticks lowered the forearm. Jaw percentage measures encoder travel. Gap in millimetres and grip force remain uncalibrated.

**Offline check.** A [fresh LeRobot read](../output/mt01-wrist/manual-check/lerobot-readback.json) paired these values. Use them as a conversion test only.

```text
Present_Position  [2104, 991, 2968, 2688, 2114, 2325]
right_arm         [-4.175824, -94.505495, 96.483516, 57.054945, 5.846154, 19.955324]
```

## Cameras

Use the **uncropped** images at the recorded width × height. Pixel coordinates start at the upper left, with u right and v down. Focal lengths and principal points are in pixels.

| Measurement | `front` · iPhone 16 Pro on shelf | `wrist` · right follower |
|---|---:|---:|
| Device name on this Mac | `iPhone Camera` | `USB HD Camera` |
| Native image | 1280 × 720 | 640 × 480 |
| Focal lengths (fx, fy) | (991.733980, 981.966312) | (461.432358, 463.513621) |
| Principal point (cx, cy) | (639.559361, 355.047017) | (319.972131, 242.488013) |
| Radial k1 | −0.009629723 | +0.050212451 |
| Radial k2 | Unfitted | −0.060256262 |
| Fit RMS, 17 views each | 0.293 px | 0.285 px |
| Held-out corner RMS | 0.489 px, 5 other views | 0.322 px, five-fold validation |

The JSON stores each native camera matrix `K` and only the fitted radial coefficients. To reproduce the OpenCV model, pack `D` in `[k1, k2, p1, p2, k3]` order with zero in unfitted slots. Those zeros were fixed during fitting. The residuals measure corner reprojection within each capture.

The original shelf fit and detections are local files in `runs/iphone-sample/calibrated/` (`calibration.json` and `detections.npz`). The [alignment guide](../scripts/align_iphone.py) embeds the same calibration. The [wrist fit](../output/mt01-wrist/wrist.json) can be reproduced from the [17 sets of corners](../output/mt01-wrist/corners.json).

### Shelf camera to table

In the original landscape feed the chair edge is on the **left**. At the middle row the near and far table edges crossed about **u = 154.0 and 1052.3 px**. The field of view spanned about **482 mm** across the table at the checkerboard. The recording reported 30.00 frames/s. The fitted lens center was **(346.906, −0.482, 654.836) mm** in the table frame.

- The origin is on the chair edge in line with the initial checkerboard center. X points away from the chair, Y left as seen from the chair and Z up. Alignment of this origin with the robot base was assumed. There is no independent base-to-table survey.
- The [print check](../experiments/mt01-home-to-ta.md#rebuilding-the-home-scene) measured 96 mm on a 100 mm scale bar. The metric fit depends on uniform scaling of that sheet. The lens pose belongs to the original shelf placement.
- Recheck the [table edges and tape](simulation/iphone-alignment.md#after-putting-the-phone-back) after reseating the phone. The observed tape opening was approximately [168 mm across by 162 mm deep](../experiments/mt01-wrist.md#home-follower-check-on-15-december).

`front.table_from_raw_opencv_m` maps **raw OpenCV camera → table** using column vectors in metres. Camera axes are right, down, forward. The matrix already incorporates the axis change in [project()](../scripts/align_iphone.py). The [standalone checker](#standalone-checker) includes both directions of this projection.

**Projection check.** The initial board center at (239.032, 0, 0) mm projects to (507.07, 361.90) px in the raw image. The exported pose reproduced all 54 reference corners with 0.147 px RMS error. Mapping the recorded corners back to the table gave median pitch **21.10 mm along the long axis and 21.13 mm along the short axis**. These share the print scale used in the fit. Use an independent ruler measurement to check physical scale.

### Wrist camera

The fixed finger appears on the **left**, the pivoting jaw on the **right**. Retain the native orientation. After [undistortion with the original K](../scripts/estimate_wrist_mount.py), two [stationary captures](../experiments/mt01-manual-check.md#pickup-view-and-lift-replay) put the top of the fixed finger at **(255.5, 309) px**. This landmark helps check framing. The [measured corners](../experiments/mt01-wrist.md#lens-verification) only reached row 329 because the gripper obscured the lower image.

There is **no independently measured wrist-to-gripper transform**. The [multi-pose comparison](../experiments/mt01-manual-check.md#how-well-the-cameras-agree) could trade off joint references against camera pose. The JSON therefore omits the experimental mount and joint corrections.

## What the bench tests established

| Recorded observation | Implication for a runner |
|---|---|
| Across the [manual](../output/mt01-wrist/manual-check/manual-01.csv) and [timed](../output/mt01-wrist/manual-check/side-timed-01.csv) logs, a [sequential six-axis read](../scripts/measure_follower.py) including torque flags took 3.81 ms median and 4.05 ms at p95. | Timestamp the read. The axes were sampled sequentially. |
| Across 40 stationary pairs in [capture one](../output/mt01-wrist/manual-check/pickup-01.json) and [capture two](../output/mt01-wrist/manual-check/pickup-02.json), absolute frame receipt skew was 7.35 ms median, 26.11 ms at p95 and 31.98 ms maximum. | Pair fresh frames by timestamps. These are host receipt times. Exposure synchronization and sensor latency remain unknown. |
| The [stationary console loop](../output/mt01-wrist/manual-check/live-inputs-uc9tcjaq.json) produced 390 target vectors in 29.22 s, about 13.3 Hz with live inputs and motor output disabled. | Measure the entire loop on the runner host. The phone recording rate alone cannot predict control cadence. |
| During a [stationary hold](../output/mt01-wrist/manual-check/tracking-check-kkrdyiyt.json) the gripper reported three isolated readings of 10.7–10.8 V. Each next sample read 12.0 V about 16.6 ms later. | Keep per-motor voltage and status with timestamps. The cause and acceptable supply range remain unverified. |
| [Upward tracking](../experiments/mt01-console-v2.md#1959-operator-run-elbow-tracking-stop) showed no encoder movement over 22 samples. The elbow retained an eight-tick goal error after shutdown. The previous attempt lost an ID 4 status packet. | Check complete feedback and compare measured positions with retained goals. A cleared moving flag did not prove arrival. |
| The elbow moved [373 ticks (32.79°) after torque release](../experiments/mt01-manual-check.md#downward-response-and-release) between the first and later readings. | An immediate stationary reading did not establish a stable resting pose. |

## Policy interface

The [home camera adapter](../scripts/check_course_home.py) registers the front image to the live table and [maps it into the policy view](../scripts/check_home_lift.py). The [front coverage check](../experiments/mt01-manual-check.md#front-camera-comparison) found 34.7% of that view outside the phone image. Preserve the distinction between the calibrated raw lens and the remapped image.

The [capture path](../scripts/align_iphone.py) delivers BGR. Convert once to RGB for the [MT-01 wrapper](../scripts/mt01_course_policy.py). Pair `front` and `wrist` with the current `right_arm` state. The wrapper returns absolute targets in the same joint order and units. The raw network's last output is a close logit, so only the decoded jaw target represents opening percent. See the [adapter contract](adapters/README.md) for the software interface.

## Standalone checker

This method keeps the original camera pose fixed throughout. It measures the scene directly, with no tape fit, crop or automatic zoom correction. Use the same raw streams as the calibration. It requires Python, NumPy and GUI-enabled OpenCV. Live snapshots also require FFmpeg with AVFoundation on macOS. No serial port, model, external calibration file or network is used.

From the repository root, define this shell function once. It runs the single Python block below directly from the page. Alternatively, copy the entire Python block to `verify_home.py` and replace `verify_home_view` with `python verify_home.py`.

```sh
verify_home_view() {
    awk '/^```python$/ {emit=1; next} /^```$/ {emit=0} emit' wiki/home_arm_params.md |
        .venv/bin/python - "$@"
}
verify_home_view selftest
```

The self-test checks the recorded encoder example and the shelf projection without opening devices. For each of the following checks, use **one** command at a time. Replace `--live` with `--image front.png` or `--image wrist.png` for a native, unmodified frame. A live call takes one video frame in memory and closes the stream. Repeat for a new frame.

```sh
verify_home_view edges --live
verify_home_view front --live --board
verify_home_view tape --live
verify_home_view front --live
verify_home_view wrist --live
verify_home_view wrist --live --board
```

| Mode | Procedure and interpretation |
|---|---|
| `edges` | Click the chair edge then the far edge. The yellow lines are the original observed edges. A positive residual means the observed edge is farther right. Repeat at different rows to reveal rotation. |
| `front --board` | Lay the original flat checkerboard on the table. The code detects the 9 × 6 interior corners. Compare the two median pitches with the actual printed grid measured with a ruler. A known mark away from the table edges also checks lateral placement. |
| `tape` | Click the **inner** corners in raw-image order ↖ ↗ ↘ ↙, starting at chair-left. Read both widths, both depths, the center and each corner in table millimetres. A wrong center with plausible spans can mean a lateral shift. Check an independent base mark before moving anything. |
| `front` | Click any table marks, tape endpoints or rear foot corners. The console reports X, Y and distance from the preceding click. For a cube top, pass `--height-mm` followed by its independently measured height and click the top-face center. Points on different planes require separate checks. |
| `wrist` | The image is undistorted at its native K. Click the top of the fixed left finger. The cross shows the recorded landmark and the console reports the pixel difference. |
| `wrist --board` | Show the complete board at several different angles in separate captures. Both board modes estimate only the board pose with the saved lens fixed. Compare corner RMS with the [held-out observations](#cameras). A single low residual cannot establish the mount or the lens calibration. |

**Right-click** to clear the clicks, **Space** to toggle markings, **Q** or **Esc** to exit. If a landmark is obscured, leave it unverified. Only interpret the tape and object coordinates once independent landmarks agree. For live stability, full strip coverage and a paired observation use the [repository checks](#check-the-cameras-and-scene) above.

<details>
<summary>Python source with full-precision measurements</summary>

```python
"""Home SO-101 camera and table measurements. No robot interface."""
import argparse
import json
import subprocess

import cv2 as cv
import numpy as np

CAL = json.loads(r'''
{
  "measured_on": "2026-12-15",
  "follower": {
    "profile": "home_right",
    "model_number": 777,
    "firmware_major": 3,
    "firmware_minor": 10,
    "operating_mode": 0,
    "cw_dead_zone_ticks": 1,
    "ccw_dead_zone_ticks": 1,
    "joints": [
      {"id": 1, "joint": "shoulder_pan", "homing_offset_ticks": 1991, "stored_limits_ticks": [803, 3500], "endpoints_measured": true},
      {"id": 2, "joint": "shoulder_lift", "homing_offset_ticks": -1124, "stored_limits_ticks": [875, 3257], "endpoints_measured": true},
      {"id": 3, "joint": "elbow_flex", "homing_offset_ticks": -998, "stored_limits_ticks": [772, 2969], "endpoints_measured": true},
      {"id": 4, "joint": "wrist_flex", "homing_offset_ticks": -1511, "stored_limits_ticks": [872, 3206], "endpoints_measured": true},
      {"id": 5, "joint": "wrist_roll", "homing_offset_ticks": -1287, "stored_limits_ticks": [0, 4095], "endpoints_measured": false},
      {"id": 6, "joint": "gripper", "homing_offset_ticks": 1204, "stored_limits_ticks": [2057, 3400], "endpoints_measured": true}
    ],
    "readback_example": {
      "present_position_ticks": [2104, 991, 2968, 2688, 2114, 2325],
      "state_deg_pct": [-4.175824175824176, -94.50549450549451, 96.48351648351648, 57.05494505494506, 5.846153846153846, 19.955323901712585]
    }
  },
  "front": {
    "device": "iPhone Camera",
    "size_px": [1280, 720],
    "K": [
      [991.7339799789972, 0.0, 639.5593610449625],
      [0.0, 981.9663123670238, 355.0470166772013],
      [0.0, 0.0, 1.0]
    ],
    "k1": -0.009629722766612942,
    "fit_rms_px": 0.29280809177370376,
    "check_rms_px": 0.4890150749971162,
    "table_from_raw_opencv_m": [
      [0.9995347294743008, 0.0017685906809646575, -0.03044990413350913, 0.3469059873404348],
      [0.0020125188379692873, -0.9999661179959533, 0.007982019044718323, -0.000481896094124062],
      [-0.030434755505236284, -0.008039586252204288, -0.9995044225566138, 0.6548360745137575],
      [0.0, 0.0, 0.0, 1.0]
    ]
  },
  "wrist": {
    "device": "USB HD Camera",
    "size_px": [640, 480],
    "K": [
      [461.4323584855787, 0.0, 319.9721307499684],
      [0.0, 463.5136212612286, 242.48801292731045],
      [0.0, 0.0, 1.0]
    ],
    "k1": 0.05021245121853951,
    "k2": -0.060256262335555026,
    "fit_rms_px": 0.2854037710788089,
    "cross_validation_rms_px": 0.32242877678040494
  }
}
''')
# Raw edge endpoints from the shelf calibration, ordered chair then far.
EDGES = np.array([[[156.13, 0.61], [151.88, 718.12]],
                  [[1054.80, 0.62], [1049.81, 718.14]]])
TIP = np.array([255.5, 309.0])  # rectified wrist pixels
T = np.array(CAL["front"]["table_from_raw_opencv_m"])
R, center_mm = T[:3, :3], 1000 * T[:3, 3]


def lens(name):
    c = CAL[name]
    return np.array(c["K"]), np.array([c["k1"], c.get("k2", 0.), 0., 0., 0.])


def raw_pixels(xyz_mm):
    # Row-vector equivalent of R.T @ (point - center).
    cam = (np.asarray(xyz_mm, float).reshape(-1, 3) - center_mm) @ R
    if np.any(cam[:, 2] <= 0):
        raise ValueError("Point behind the camera")
    return cv.projectPoints(cam, np.zeros(3), np.zeros(3), *lens("front"))[0][:, 0]


def table_xy(uv, height_mm=0.):
    raw = np.asarray(uv, float).reshape(-1, 1, 2)
    xy = cv.undistortPoints(raw, *lens("front"))[:, 0]
    rays = np.column_stack((xy, np.ones(len(xy)))) @ R.T
    scale = (height_mm - center_mm[2]) / rays[:, 2]
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("No forward intersection with this plane")
    return center_mm[:2] + rays[:, :2] * scale[:, None]


def selftest():
    arm = CAL["follower"]
    lo, hi = np.array([j["stored_limits_ticks"] for j in arm["joints"]]).T
    record = arm["readback_example"]
    ticks = np.array(record["present_position_ticks"])
    state = (ticks - (lo + hi) / 2) * 360 / 4095
    state[-1] = 100 * (ticks[-1] - lo[-1]) / (hi[-1] - lo[-1])
    np.testing.assert_allclose(state, record["state_deg_pct"])
    board = np.array([[239.032, 0., 0.]])
    uv = raw_pixels(board)
    np.testing.assert_array_equal(uv.round(2), [[507.07, 361.90]])
    np.testing.assert_allclose(table_xy(uv), board[:, :2], atol=1e-8)
    print("Recorded state and projection verified offline.", state, uv.round(2))


def capture(name, image):
    c = CAL[name]
    w, h = c["size_px"]
    if image is not None:
        frame = cv.imread(image, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    else:
        fmt = "nv12" if name == "front" else "uyvy422"
        args = ["ffmpeg", "-v", "error", "-nostdin", "-f", "avfoundation",
                "-framerate", "30", "-video_size", f"{w}x{h}", "-pixel_format", fmt,
                "-i", c["device"] + ":none", "-an", "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        data = subprocess.run(args, stdout=subprocess.PIPE, check=True, timeout=20).stdout
        if len(data) != w * h * 3:
            raise ValueError("Incomplete camera frame")
        frame = np.frombuffer(data, np.uint8).reshape(h, w, 3)
    if frame is None or frame.shape != (h, w, 3):
        raise ValueError(f"{name} requires an uncropped {w} x {h} frame")
    return frame


def board_check(frame, name):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    found, corners = cv.findChessboardCornersSB(gray, (9, 6), flags=cv.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        raise ValueError("Unverified. All 54 corners must be visible")
    uv = np.ascontiguousarray(corners.reshape(-1, 2), dtype=float)
    # Unit squares suffice for reprojection. No assumed physical square size.
    obj = np.column_stack((np.mgrid[:9, :6].T.reshape(-1, 2), np.zeros(54)))
    ok, r, t = cv.solvePnP(obj, uv, *lens(name))
    if not ok or t[2, 0] <= 0:
        raise ValueError("Unverified board pose")
    err = cv.projectPoints(obj, r, t, *lens(name))[0][:, 0] - uv
    print("Board corner RMS (px)", np.sqrt(np.mean(np.sum(err**2, axis=1))))
    if name == "front":
        grid = table_xy(uv).reshape(6, 9, 2)
        for label, axis in (("long", 1), ("short", 0)):
            pitch = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
            print(label, "median pitch (mm)", np.median(pitch))
        print("Board center X,Y (mm)", grid.mean(axis=(0, 1)))


def tape_report(uv):
    xy = table_xy(uv)
    if not cv.isContourConvex(xy.astype(np.float32)):
        raise ValueError("Unverified corner order")
    a, b, c, d = xy
    if not (a[0] < b[0] and d[0] < c[0] and a[1] > d[1] and b[1] > c[1]):
        raise ValueError("Use near-left, far-left, far-right, near-right")
    norm = np.linalg.norm
    print("Inner corners X,Y (mm)", xy.round(2))
    print("Width near/far (mm)", np.round([norm(a-d), norm(b-c)], 2))
    print("Depth left/right (mm)", np.round([norm(a-b), norm(d-c)], 2))
    print("Opening center X,Y (mm)", xy.mean(axis=0).round(2))


def inspect(frame, mode, height):
    title = "Home SO-101 / " + mode
    clicks = []
    limit = {"edges": 2, "tape": 4}.get(mode)
    if mode == "wrist":
        k, d = lens("wrist")
        frame = cv.undistort(frame, k, d, None, k)

    def click(event, u, v, flags, param):
        if event == cv.EVENT_RBUTTONDOWN:
            clicks.clear()
        if event != cv.EVENT_LBUTTONDOWN or len(clicks) == limit:
            return
        clicks.append((u, v))
        try:
            if mode == "edges":
                edge = EDGES[len(clicks)-1]
                ref = np.interp(v, edge[:, 1], edge[:, 0])
                print("Edge", len(clicks), "u minus reference (px)", round(u-ref, 2))
            elif mode == "wrist":
                print("Tip minus reference (u,v px)", np.array([u, v]) - TIP)
            elif mode == "tape" and len(clicks) == 4:
                tape_report(clicks)
            elif mode == "front":
                pts = table_xy(clicks[-2:], height)
                print("X,Y (mm)", pts[-1].round(2))
                if len(pts) == 2:
                    print("Distance (mm)", round(np.linalg.norm(pts[1]-pts[0]), 2))
        except ValueError as exc:
            print(exc, "Right-click to clear.")

    cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(title, click)
    show = True
    try:
        while True:
            view = frame.copy()
            if show:
                if mode == "wrist":
                    cv.drawMarker(view, tuple(np.rint(TIP).astype(int)), (0, 255, 255))
                else:
                    for p, q in np.rint(EDGES).astype(int):
                        cv.line(view, tuple(p), tuple(q), (0, 255, 255), 1)
                for i, p in enumerate(clicks, 1):
                    cv.circle(view, p, 3, (255, 0, 255), -1)
                    cv.putText(view, str(i), p, cv.FONT_HERSHEY_SIMPLEX, .6, (255, 0, 255), 2)
                if mode == "tape" and len(clicks) == 4:
                    cv.polylines(view, [np.int32(clicks)], True, (255, 0, 255), 1)
            cv.imshow(title, view)
            key = cv.waitKey(30) & 255
            if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                show = not show
    finally:
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("selftest", "edges", "front", "tape", "wrist"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true")
    source.add_argument("--image")
    parser.add_argument("--board", action="store_true")
    parser.add_argument("--height-mm", type=float)
    a = parser.parse_args()
    if a.mode == "selftest":
        return selftest()
    if not a.live and not a.image:
        parser.error("Choose --live or --image FILE")
    if a.board and a.mode not in ("front", "wrist"):
        parser.error("--board needs front or wrist")
    if a.height_mm is not None:
        if a.mode != "front" or a.board:
            parser.error("--height-mm needs front point mode")
        if not 0 <= a.height_mm < center_mm[2]:
            parser.error("Height must lie between the table and the shelf camera")
    name = "wrist" if a.mode == "wrist" else "front"
    frame = capture(name, a.image)
    if a.board:
        return board_check(frame, name)
    inspect(frame, a.mode, a.height_mm or 0.)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, cv.error) as error:
        raise SystemExit(f"Unverified. {error}")
```

</details>
