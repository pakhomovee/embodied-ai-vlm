# Scripted policy benchmark

Tested `scripted_policy_eval.py` with the [benchmark runner](../BENCHMARKS.md) on station_8490 using normalized commands. Each task used seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9. SAPIEN rendered the camera images with SwiftShader (CPU).

## Results

| Task | Successes | Rate | Other outcomes |
| --- | ---: | ---: | --- |
| Lift | 8/10 | 80.0% | error (2) |
| Stack | 10/10 | 100.0% | — |
| Sort | 0/10 | 0.0% | error (3), timeout (7) |
| Overall | 18/30 | 60.0% | error (5), timeout (7) |

Only simulator success counts as a pass. Errors count as unsuccessful trials.

## Episodes

[Raw results](results.jsonl) include wall time in seconds.

| Task | Seed | Steps | Outcome |
| --- | ---: | ---: | --- |
| Lift | 0 | 403 | success |
| Lift | 1 | 398 | MotionStalled: lift motion did not settle |
| Lift | 2 | 334 | success |
| Lift | 3 | 398 | success |
| Lift | 4 | 381 | success |
| Lift | 5 | 320 | success |
| Lift | 6 | 399 | success |
| Lift | 7 | 413 | MotionStalled: lift motion did not settle |
| Lift | 8 | 334 | success |
| Lift | 9 | 407 | success |
| Stack | 0 | 784 | success |
| Stack | 1 | 344 | success |
| Stack | 2 | 377 | success |
| Stack | 3 | 785 | success |
| Stack | 4 | 757 | success |
| Stack | 5 | 367 | success |
| Stack | 6 | 815 | success |
| Stack | 7 | 357 | success |
| Stack | 8 | 375 | success |
| Stack | 9 | 800 | success |
| Sort | 0 | 1350 | timeout |
| Sort | 1 | 1350 | timeout |
| Sort | 2 | 1350 | timeout |
| Sort | 3 | 1350 | timeout |
| Sort | 4 | 1242 | MotionStalled: approach motion did not settle |
| Sort | 5 | 1341 | MotionStalled: approach motion did not settle |
| Sort | 6 | 1350 | timeout |
| Sort | 7 | 1072 | MotionStalled: approach motion did not settle |
| Sort | 8 | 1350 | timeout |
| Sort | 9 | 1350 | timeout |
