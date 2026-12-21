# Station calibration and front-view roll experiment

Use the [TA guide](../../console/mt06_b/CALIBRATION.md) or [home guide](../../console/mt06_b/HOME_ARM.md). The station calibration is reusable while the physical equipment, camera framing, arm placement and encoder profiles stay fixed.

## Which quantities transfer?

The TA station takes one validated Sort scan per arm. The right scan supplies the shared front pose. The left scan independently checks registration over both sides of the table. The fitter retains the Sort base and roll priors and solves the other four angular offsets, wrist camera pose adjustment and focal length. These are effective estimates conditional on the fixed geometry. A single checkerboard plane cannot independently validate arm-base placement.

For task changes, the policy converts raw follower degrees to the same fitted coordinates for all tasks. It reverses this conversion on each target. Image alignment uses the measured source geometry, and computes destination rays from the selected task's simulated wrist model at the corrected joint pose. Front maps are generated separately for the single and dual reference views. These remaps approximate objects by a horizontal plane 15 mm above the table. Task starting poses and command limits remain with their original controllers.

The home rig has a single right arm. Its local Lift launcher uses the home camera pipeline and reads the fitted angles. The portable single-arm adapter uses the station's raw camera geometry. A home profile cannot supply a missing left follower for Sort.

## Roll evidence

The checkerboard wrist fit cannot distinguish rotation about the joint from a counterrotation of the camera mount. The [front-view estimator](../../console/mt06_b/roll_fit.py) uses the outline of each finger, derived from the supplied fixed and moving meshes by [build_jaw_outline.py](../../console/mt06_b/build_jaw_outline.py). It uses the front camera registration, the first four offsets, measured roll and jaw opening. It searches an absolute roll zero correction plus a common pixel translation. It has no direct dependence on wrist camera extrinsics. Incorrect jaw geometry, other joint errors and occlusion can bias it.

| Observation set | Usable views | Result |
|---|---:|---|
| Home, six saved positioning sessions | 7 of 19 | No session met angle diversity and repeatability checks |
| Sort demonstration 68, left | 0 of 62 | No estimate |
| Sort demonstration 68, right | 0 of 62 | No estimate |
| Synthetic left with +6° offset | 5 of 9 | +4.5° |
| Synthetic right with +6° offset | 9 of 9 | +6.0° |

Home used the saved iPhone calibration and the manual offsets. In session `teat_t1r`, four frames gave +1.5° at the same encoder reading. This only tests repeatability at that pose. Session `_f8op1q2` gave −4.5° and 0° at the same reading, with the first excluded for ambiguity. The previous eight-pose sweep contains wrist frames only.

The demonstration check sampled every sixth frame of recorded Sort episode 68 at 30 Hz, starting at 221.9 s in front video file 003. It used the paired demo encoder spans and the Sort B reference camera, without a new measured front pose. Those moving views are a stress test, not a held-out station calibration. Synthetic scenes used the same outline geometry for rendering and fitting, so they check implementation and reveal bias even under favorable conditions.

**No physical roll correction was accepted.** The TA policy keeps B for roll and the home policy keeps zero. The new automated scans retain the front views at settled poses for a better test. Inspect `front-roll/roll.json` and both finger contours. If the jaw edges remain ambiguous, a rigid marker with measured orientation relative to the gripper would provide an independent reference.

## Offline verification

One v3 station exported from two synthetic Sort fits passed original v2 console readiness with recorded video for all three tasks. On 11 recorded observations per task, comparing normalized targets converted back to degrees and jaw percentage against direct degree mode gave maximum differences of 0.0000040 for Lift, 0.0000052 for Stack and 0.0000040 for Sort. This measures software agreement. A physical grasp and cross-task success rates remain untested.
