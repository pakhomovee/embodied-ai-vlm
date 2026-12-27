# Measuring finger flex in the Home Copy pilot

A motor can report the right angle while the finger bends under load. Two faint marks on the moving finger are visible in the wrist video. We can measure their shift relative to the unloaded finger at the same encoder reading. This gives a check on the gripper model independent of the cube tracker.

## Reproduce

Run from the repository root with the [pilot recordings](../dataset/home-pilot/README.md) in place.

```sh
uv run --locked --with scipy python -m scripts.home_copy_jaw 2 3a 3b 4
```

The [audit](../scripts/home_copy_jaw.py) writes `jaw-reference.json` and one `jaw-<take>.json` per pickup under `output/home-copy-sim/`. Omitting the labels scores all five pickups. This is an offline CPU check. It never moves hardware.

## What it measures

1. Learn the image position of each mark versus encoder reading from the free-motion recording alone. Average the grayscale frames at each steady reading, then fit two dark spots with independent local illumination gradients. The estimates use the wrist camera's native pixels.
2. Omit each interior reading in turn and fit the two quadratic paths again. Across eight distinct openings from 7.22% to 22.19%, the six interior checks give errors of 0.20 to 1.57 pixels per mark. The code rejects extrapolation.
3. For pickups, keep readings below 18% for at least 250 ms, exclude the initial closed position and trim 250 ms from each end. Pool at least 15 steady frames per reading. Subtract the free-motion prediction at the measured angle from the observed spot positions.
4. In a separate replay, send the recorded commands to PhysX. Project the marks on the moving jaw and on its rigid carrier at the same instant. Their difference is the simulated flex. The measured states and pixels are used for scoring only, apart from the initial joint state and scene setup.

## Results on the four development pickups

Each error is the mean distance in pixels across two marks, weighted by frame count across groups within a recording. The last row gives each recording equal weight. The two greens share a cube.

| Recording | Frames | Observed displacement | PILOT flex error | PILOT including motor error |
| --- | ---: | ---: | ---: | ---: |
| Red | 537 | 3.93 | 2.05 | 2.69 |
| Green | 347 | 6.09 | 3.48 | 3.77 |
| Green retry | 304 | 8.41 | 6.77 | 6.86 |
| Yellow | 256 | 6.02 | 4.36 | 2.82 |
| Mean | | 6.11 | 4.16 | 4.03 |

The observed displacement is the error a rigid finger would have at the measured angle. The flex column tests the passive joint alone. The last column adds the change in the unloaded prediction caused by the simulated encoder error. Those two errors can partly cancel. On the green retry, the simulated motor averaged 15.58% opening versus 15.56% measured, while the finger moved too far.

The marks are on the body of the moving finger. Lighting, spot localization, lens geometry, the assumed local mark coordinates and pooling multiple frames all affect the measurement. These frames are highly correlated. The check cannot uniquely identify material stiffness, gear play, force or the contact patch at the tip. Use the [cube tracker](home-copy-tracking.md) and [contact replay](home-copy-refined.md) alongside it.
