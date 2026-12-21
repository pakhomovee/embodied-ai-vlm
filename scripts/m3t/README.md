# M3T feasibility on Sort

The standalone adapter uses the DLR RegionModality, RegionModel and focused depth renderer from 3DObjectTracking commit `f02106186a1e756450226b3b793e309506817c58`. The adapter combines the per-camera gradients and Hessians in cube-local coordinates. Each case starts from the existing stereo pose and retains its estimated exposure displacement. Five correspondence updates are run. Motion, contact and recovery are outside this experiment.

The Mac build uses native CMake, Eigen, GLEW, GLFW, libomp and OpenCV (tested with OpenCV 5.1). The build copies two upstream renderer sources into its build directory to add the Cocoa forward-compatible context flag and make the depth-only OpenGL pass explicit. Run the executable in a desktop session so GLFW can create its hidden context.

```sh
sh scripts/m3t/build.sh "$PWD/runs/m3t/upstream/M3T"
.venv/bin/python -m scripts.m3t.replay prepare
.venv/bin/python -m scripts.m3t.replay run
.venv/bin/python -m scripts.m3t.synthetic
.venv/bin/python -m scripts.m3t.replay report
```

Open `runs/m3t/index.html`. The inputs come from the original frame caches and the unified camera and joint calibration. A passing round-trip check means the rectification uses the same ray model as replay. It measures software consistency only. The renderer uses the fixed gripper and moving jaw meshes. Real-image fitting uses both fresh views, including the estimated time offset, and a single rotation per case. The timing guard variant holds the current translation when the next stored pose is unknown. Results are saved outside the simulator.

The per-view values in metrics.json are percentages of detected green pixels outside the full projected cube with 3 px tolerance overhead and 12 px at the wrist. The denominator is the same before and after within a camera. The metric can miss excess projected silhouette and can include wrongly segmented pixels. The two illustrative overhead edge traces separately measure absolute distances to the projected hull. Selected cases are known regressions, so this experiment does not establish archive-wide performance. Native outputs were byte-identical across two executions.

The synthetic suite uses 24 known-pose snapshots and varies the wrist view. It runs both occlusion settings on the same 12 obstructed images. It tests local convergence from a perturbed seed and does not cover the full planned matrix of sliding, blur and occlusion percentages.

## M3 redetection and recovery

After preparing the M2 inputs, run `.venv/bin/python -m scripts.m3t.m3`. Open `runs/m3t/m3/index.html`. This offline pilot runs the nine difficult Sort-left green cube frames. Each camera finds the green patch from the original RGB image without using a predicted region. An overhead table fit, rays at multiple heights, two-camera ray intersection, plausible square-face IPPE solutions and nearby supported trajectory poses seed local refinement. Hypotheses are ranked by missed visible area and contour distance in both native images. Up to five distinct seeds per case go through the native M3T adapter. Repeated images are excluded.

The M3T gate allows at most 0.75 percentage points of missed-area regression and at most 0.2 normalized units of median contour regression in either view. It requires a strict improvement in aggregate cost, two fresh detected observations and a cube above the support plane within a 1 mm allowance. The final selector also protects views that already fit the guarded stereo baseline. These tolerances are engineering choices for this pilot. The accepted update count is relative to each seed, so it can exceed the number of final selected updates.

The projection screen requires a plausible pose, no more than 10% of detected green area outside the tolerated projection in either view, and median contour-to-hull distance no more than twice that view's pixel tolerance. The screen counts all nine frames and fails unresolved cases. A clipped patch can supply projection evidence but weakly constrains depth. Occlusion can produce observed contour edges inside an otherwise correct cube hull. The same image evidence informs both fitting and scoring, so the screen cannot certify the 99% within 3 mm target. The test contains known difficult examples selected before this stage and does not estimate full archive accuracy.
