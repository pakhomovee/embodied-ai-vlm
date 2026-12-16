# Lift and Stack Calibration Stress Test

`final/stress_test.py` runs fixed-seed Lift (seed 2) and Stack (seed 75) simulations with six calibration cases: nominal, alternating ±1° residual joint offsets, ±10 mm top-camera translation, and a combined joint/camera offset. The camera displacement is applied to the camera pose used for image interpretation; the rendered camera remains in its nominal position.

Run from the repository root with `uv run --project final python final/stress_test.py`. Each trial runs in an isolated process with a 120-second timeout. Results are written to `final/stress_test.csv`; `pass` means the simulator reported task success.

## Results

Run the command above to populate `final/stress_test.csv`. Results depend on simulator runtime and are not checked into source control as fixed expectations.
