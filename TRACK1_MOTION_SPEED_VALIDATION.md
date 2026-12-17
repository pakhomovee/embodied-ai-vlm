# Track 1 motion speed validation

Five sequential runs per task with 1.5× commanded arm speed, automatic grasps and default calibration. Reference seeds are 2 for Lift and 75 for Stack and Sort. Sort places red on the right and green on the left. SwiftShader renders headlessly. Wall time includes process startup and teardown.

| Task | Run | Wall time (s) | Result |
| --- | ---: | ---: | --- |
| Lift | 1 | 8.01 | pass |
| Lift | 2 | 7.34 | pass |
| Lift | 3 | 7.18 | pass |
| Lift | 4 | 7.21 | pass |
| Lift | 5 | 7.31 | pass |
| Stack | 1 | 8.57 | pass |
| Stack | 2 | 8.72 | pass |
| Stack | 3 | 8.75 | pass |
| Stack | 4 | 8.48 | pass |
| Stack | 5 | 8.49 | pass |
| Sort | 1 | 10.92 | pass |
| Sort | 2 | 10.89 | pass |
| Sort | 3 | 10.89 | pass |
| Sort | 4 | 10.86 | pass |
| Sort | 5 | 10.79 | pass |

| Task | Maximum wall time (s) | Result of slowest run | Passed |
| --- | ---: | --- | ---: |
| Lift | 8.01 | pass | 5/5 |
| Stack | 8.75 | pass | 5/5 |
| Sort | 10.92 | pass | 5/5 |
