"""Launch the calibrated home CPU Lift console. Motion starts from its Run button."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from console.mt06_b import home_arm as arm
from scripts import mt01_home_ta as home
from joint_units import SINGLE_LIMITS_DEG

POLICY = Path(__file__).with_name("home_cpu_lift.py").resolve()


class Controller(home.MacController):
    def uses_home_lift(self, task):
        return (
            any(task is home.ta.TASKS[n] for n in ("lift", "stack"))
            and self.submission == POLICY
        )

    def execute_operation(self, operation, name):
        if operation != "release" and (
            name not in ("lift", "stack")
            or self.normalized
            or self.submission != POLICY
            or self.arms["right_arm"] != home.RIGHT
        ):
            raise ValueError(
                "Select the CPU policy, home_right and Lift or Stack in degree units."
            )
        try:
            result = super().execute_operation(operation, name)
            if operation == "run" and name == "stack":
                raise RuntimeError("Stack run ended before withdrawal completed.")
            return result
        except home.HoldComplete:
            self.gate.check()
            return f"CPU {name.title()} trajectory complete. Jaw released. Verify cube placement visually."

    def lift_offset(self, base):
        return np.r_[self.angles, 0.0, 0.0]

    def fitted_lift(self, policy, base):
        offset = self.lift_offset(base)
        policy.camera_center = self.front_cal["camera_to_table_sapien_m"][:3, 3] * 1000
        policy.limits = SINGLE_LIMITS_DEG[:5].T + offset[:5]
        return home.FittedLift(policy, offset)

    def camera_workers(self):
        return home.ta.CameraWorkers(
            self.frames,
            partial(home.capture, front_cal=self.front_cal, require_registration=True),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Run the console readiness check"
    )
    parser.add_argument("--task", choices=["lift", "stack"], default="lift")
    args = parser.parse_args()
    sel = arm.read(arm.ACTIVE_FIT)
    report = arm.ACTIVE_FIT.parent / sel["report"]
    session = sel.get("front_session")
    controller = Controller(
        {"left_arm": ("", ""), "right_arm": home.RIGHT},
        {},
        submission=POLICY,
        normalized=False,
    )
    controller.lift_until_stopped = True
    controller.angles = home.home_fit_angles(report)
    controller.front_cal = home.pipeline_front_calibration(
        Path(session) / "settings.json" if session else report
    )
    controller.camera_ports = {
        "left_wrist": "Unused",
        "front": home.FRONT,
        "right_wrist": home.DEVICE,
    }
    with home.session_log():
        if args.check:
            return home.ta.run_headless(controller, "check", args.task)
        root = home.ta.tk.Tk()
        window = home.MacConsole(root, controller)
        window.task.set(args.task)
        window.select_task()
        root.title("Home CPU Lift and Stack")
        try:
            root.mainloop()
        finally:
            controller.gate.latched.set()
            if window.port_finder:
                window.port_finder.close()
            window.cameras.close()


if __name__ == "__main__":
    main()
