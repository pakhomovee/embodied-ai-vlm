# MT-01 in the Track 1 v2 console

Extract the entire `mt01-ta-console.zip` directory on the lab machine. It includes
the course console, recorded Lift episode, MT-01 checkpoint and left-mounted
wrist adapter. Keep the directory layout intact. A Git checkout alone can lack
the weights under `runs/`.

Use the lab's Linux Python 3.12 environment with Tkinter and LeRobot with
Feetech support. The course lists LeRobot 0.7.0. The Python dependencies for
the console and checkpoint are listed in
`guidance/track1_robot_console/requirements.txt` and
`runs/iphone-sample/calibrated/mt01/requirements.txt`.
Set `MT01_PYTHON` to an absolute interpreter path to override the active Python.

From the extracted folder, check the policy on the included recording.

```sh
sh "MT-01 TA Console.command" --check
```

For the recorded desktop demo, including on the development Mac, use
`sh "MT-01 TA Console.command" --simulate`. These modes use virtual followers.
The images come from a recording and do not react to policy actions.

To open the live console in the lab, run

```sh
sh "MT-01 TA Console.command"
```

The window opens on **Lift** with `scripts/mt01_course_policy.py` selected.
Leave **Normalized** unchecked for joint angles in degrees and jaw opening
in percent. The console loads the model on the policy check. Opening the
window starts the camera preview and leaves the follower ports unassigned.
Use **Device ports** for the lab's saved calibration ID and actual devices.
The **Right wrist** field is the camera on the right follower, including when
its bracket is on the left side of that arm. The adapter assumes the home
left-side view. Verify the mounting geometry before using it on a different arm.

The launcher leaves Reset, Check, Run and torque management to the course
console. It does not guarantee uninterrupted torque. The recorded check
only tests policy integration. The home elbow's tracking stop remains unresolved.
Console logs go to `runs/console-v2/`.
