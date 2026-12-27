# Scripted policy evaluation

This port of jonas/scripted-policy uses the TA console prompt to choose Lift, Stack or Sort. It uses the default follower calibration, automatic grasp planning and red on the right for Sort. Forward kinematics uses SciPy and the supplied SO101 URDF. Holds count simulator steps at 30 Hz.

## Setup

Follow [the simulator setup](../SIMULATOR_TA_INTERFACE.md). Leave Normalized checked and choose the task in the console.

## Results

With synthetic front-camera cube silhouettes and home joint readings, the TA adapter returned a pose hold followed by two motion targets for each task. Lift and Stack produced six values per target and Sort produced twelve. Full physics episodes remain untested.

The simulator supplies per-arm calibration scales for all tasks. The standalone TA console omits them for Lift, so the policy reads the active follower’s LeRobot calibration if available, otherwise it uses the TA reference spans. The arm speed multiplier increased from 1.5 to 3.0. Gripper timing and holds are unchanged.

An adapter smoke test with a synthetic one-degree motion passed for all three tasks in both modes. It checked arm order, gripper preservation and the 4.5-degree maximum stride.

The faster Lift run stopped because the next shoulder lift waypoint was 9.533° ahead of the measured angle. The policy now repeats the last checked target for up to 30 cycles while waiting for the next waypoint to fall within 8°. A test using the logged shoulder positions and synthetic follow-up readings verified holding, resuming, timeout and immediate rejection of excessive lag on the previous target.

### Stack wrist overshoot (2026-12-27)

The last Stack reading in `simulator-ta-interface/outputs/console.jsonl` converted to 94.015° wrist flex. Using that reading with a synthetic multi-step move to 93.99° and mocked follower feedback reproduced the 94° limit error. Bounding the interpolation start made the move pass. An out-of-range goal still raised the error. The full scene was not rerun.
