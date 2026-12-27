# Home Copy • motor and contact validation

Use [the refined profile](home-copy-refined.md) with `--refined` for the updated encoder, fingertip and cube models and the release analysis.

Use `--physical` to replay Evgenii’s Home Copy commands with the calibrated drive. The original profile remains the default so existing results are reproducible. This calibration applies to the home robot only.

## What changed

The original drive used a common delay and linear compensation. The new model uses per-joint delay, filtering, load-dependent deflection and friction at 240 Hz. It sets torque-limited PhysX position targets. A spring lets the moving finger deflect by up to 2.5 mm. Gravity, collisions and friction govern the cube throughout grasp, transfer and release. The same parameters run on every take. The public interface still accepts five joint angles in degrees and a jaw opening in percent. The extra passive joint is internal.

## Results against the real robot

Pilot data at `2c115b1` include 5,308 command sends and 5,315 encoder samples in six takes. Each replay starts from the first encoder reading and the initial scene estimate. It applies the actual transmitted targets at their recorded times rounded up to the next physics tick. Subsequent encoder readings and video are used for scoring only. A regression test changes all subsequent encoder values by eight units and checks that the blue cube's peak and endpoint stay the same.

Each pair below gives **original → calibrated**. Lower is better. Means give equal weight to each applicable take. Arm error is mean absolute error over five joints. Tool error is mean 3D distance from the tool position calculated from the recorded joints using the same robot geometry. It measures tracking and cannot establish absolute world accuracy. Grip error is jaw opening error in percentage points while holding. End error is horizontal distance from the final cube center estimated in the phone video, including the missed placement.

| Take | Arm (°) | Tool (mm) | Grip (pp) | End (mm) | Rotation (°) |
|---|---:|---:|---:|---:|---:|
| 1 • free motion | .399 → .082 | 3.38 → .55 | — | — | — |
| 2 • red | .428 → .087 | 2.82 → .63 | 1.48 → .18 | 5.45 → 3.52 | 13.49 → 5.52 |
| 3a • green miss | .469 → .091 | 3.76 → .66 | .48 → .17 | 4.23 → 3.20 | 2.23 → 3.77 |
| 3b • green retry | .470 → .080 | 3.22 → .58 | 1.20 → .39 | 3.05 → 2.22 | .03 → 7.26 |
| 4 • yellow | .407 → .079 | 3.42 → .56 | .16 → .42 | 2.61 → 4.74 | 2.77 → 1.88 |
| 5 • blue, excluded from fit | .511 → .097 | 4.33 → .81 | 1.24 → .05 | 8.95 → 3.59 | 13.33 → 10.90 |
| **Mean** | **.447 → .086** | **3.49 → .63** | **.91 → .24** | **4.86 → 3.45** | **6.37 → 5.86** |

Mean per-take 95th percentile tool error fell from 7.56 to 1.35 mm. Mean jaw error over the entire recordings fell from .448 to .114 percentage points. Both models reproduced the four broad placement successes and the green miss. On 3a the calibrated cube finishes about 89 mm from the intended target, yet only 3.2 mm from where the real cube ended. That distinction matters when judging fidelity.

## How much to trust contact

- **Grasp and release.** Real contact is approximated by the jaw being below 18% for at least 250 ms, excluding an initially closed jaw. Simulation requires nonzero impulses on both fingers for at least 250 ms. Each model found six sustained holds, including a regrasp on 3b. Mean absolute start and end discrepancies fell from 33 and 20 ms to 25 and 12 ms. Red still starts 71 ms early. Encoder samples are roughly 40 ms apart. The smaller numbers cannot establish exact contact timing. Grip error excludes 250 ms at each end.
- **Wrist camera.** Compare the center of the visible color hull with the projected cube hull in the calibrated wrist view. Mean discrepancies in pixels fell from 30.9 to 25.0 on approach (75 frames), 17.7 to 10.8 during holds (597 frames, every third frame) and 20.4 to 16.6 after release (77 frames). Approach and release use half-second windows. Blue worsened after release from 13.2 to 15.8 px. Visibility, occlusion, lens calibration and host timestamps limit this check.
- **Landing.** Phone segmentation uses the existing approximate 20 mm ray height. Final rotation uses annotated top corners modulo 90°. Yellow landed farther from the measured endpoint. The green retry gained about 7° of rotation error. These recordings do not measure force, impact impulse or true 3D slip.
- **Sensitivity.** Perturbing initial X, Y or yaw individually by ±2 mm or ±4° yielded 28 of 30 lifts ending within 10 mm of the original observed endpoint. On 3a a −2 mm X shift or +4° yaw caused a missed grasp. These are synthetic sensitivity checks. No corresponding perturbed real trials exist.

## Calibration and scope

Fit the arm on 1, 2, 3a, 3b and 4, and free jaw motion on 1 alone. The offline fitter uses simulated gravity estimates, a robust per-take weighted loss, seeded differential evolution and Nelder–Mead. Full PhysX replay evaluates the result. Shared jaw contact settings were selected separately using holding error, landing and small perturbations on non-blue takes. Effective spring stiffness is 2,300 N/m, jaw zero correction 0.5° and static/dynamic friction 0.65/0.5525. These are effective parameters inferred from behavior.

Blue was excluded from parameter selection. Its footage and baseline results were available, so treat this as one held-out example. Refitting the arm with each color excluded in turn gave .080–.104° mean absolute arm error across the five excluded pick takes. Those additional folds reuse the contact parameters and only test motor fitting. The six recordings cover single cubes. Multi-cube stacking, collisions with towers and other speeds remain unvalidated. For a stronger check, collect unseen repeated picks with varied yaw, marginal grasps and stack releases, synchronized camera times and force or motor current if available.

## Reproduce

Follow the [Home Copy setup](home-copy-simulator.md). From the repository root with Python 3.12 and the project dependencies installed, run the following offline checks.

```sh
python -m scripts.home_copy_replay --physical 5
python -m scripts.home_servo_audit
python -m scripts.home_servo_audit --perturb
PYTHONPATH=tests:src:. python -m unittest test_home_servo test_home_copy_sim test_home_copy test_simulation
```

The audit writes `output/home-copy-sim/audit-*.json` and `perturb-*.json`. Optional refits require SciPy and a C++17 compiler on Linux. `python -m scripts.home_servo_fit` writes `without-blue.json`. Add `--fold all` to refit each color. This only replaces the fitted motor coefficients in the candidate files. It leaves the shared contact settings and installed profile unchanged.

```python
from so101.simulator.home_copy import HomeCopy, PHYSICAL

sim = HomeCopy(config=PHYSICAL)
```
