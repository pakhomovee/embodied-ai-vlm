# Scripted policy evaluation

This port of jonas/scripted-policy uses the TA console prompt to choose Lift, Stack or Sort. It uses the default follower calibration, automatic grasp planning and red on the right for Sort. Forward kinematics uses SciPy and the supplied SO101 URDF. Holds count simulator steps at 30 Hz.

## Setup

Follow [the simulator setup](../SIMULATOR_TA_INTERFACE.md). Keep degree mode selected and choose the task in the console.

## Results

With synthetic front-camera cube silhouettes and home joint readings, the TA adapter returned a pose hold followed by two motion targets for each task. Lift and Stack produced six values per target and Sort produced twelve. Full physics episodes remain untested.
