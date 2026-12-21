"""Use the course Lift loop on live joint and camera readings. No motor output path."""

import argparse
import json
import time
from contextlib import ExitStack
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np

from scripts.check_course_home import Cameras, check_pair, check_phone, phone
from scripts.check_home_lift import DEVICE, front_map, home_correction
from scripts.follower_ranges import normalized
from scripts.lift_handoff import CourseLiftController, calibration_summary, run_after_reset
from scripts.lift_home import PORT, PROFILE, classify, validate
from scripts.measure_follower import JOINTS, SNAPSHOT, positions, verify


class Complete(Exception):
    pass


class OutputMonitor:
    """Only receives a read callback. No serial port or servo configuration interface."""

    def __init__(self, sample, limit=390):
        self.sample = sample
        self.limit = limit
        self.start = np.asarray(sample())
        self.proposals = []
        self.targets = []
        self.times = []

    def get_observation(self):
        q = np.asarray(self.sample())
        if np.max(abs(q - self.start)) > 4:
            raise RuntimeError("The arm moved during the stationary check")
        self.q = normalized(PROFILE, q)
        if not classify(self.q)[0].all():
            raise RuntimeError("Arm outside the strict Lift reset tolerance")
        return {f"{j}.pos": a for j, a in zip(JOINTS, self.q, strict=True)}

    def record(self, target):
        self.targets.append(target.copy())
        self.proposals.append(target - self.q)
        self.times.append(time.monotonic())
        if len(self.proposals) == 1:
            print("First proposed changes", self.proposals[0].round(3), flush=True)
        if len(self.proposals) >= self.limit:
            raise Complete

    def report(self):
        values = np.asarray(self.proposals)
        return {
            "mode": "stationary live inputs, no motor output",
            "physical_commands": 0,
            "lift_target_review": calibration_summary(self.targets),
            "ticks": self.start.tolist(),
            "targets_seen": len(values),
            "elapsed_s": round(self.times[-1] - self.times[0], 3),
            "first_changes": values[0].round(3).tolist(),
            "first_five_elbow_changes_deg": values[:5, 2].round(3).tolist(),
            "max_abs_difference": np.max(abs(values), axis=0).round(3).tolist(),
        }


class LiveInputs(CourseLiftController):
    def __init__(self, cameras, *, correction=None):
        super().__init__(np.zeros(6, dtype=np.float32) if correction is None else correction)
        self.cameras = cameras

    def open_robots(self, sides, robots, *, normalized=False):
        raise RuntimeError("Device control unavailable in read-only mode")

    def camera_samples(self, task):
        return self.cameras.pair()

    def check_loop(self, monitor):
        if not classify(normalized(PROFILE, monitor.start))[0].all():
            raise RuntimeError("Arm outside the strict Lift reset tolerance")
        try:
            run_after_reset(self, monitor, monitor.record)
        except Complete:
            result = monitor.report()
        else:
            if not monitor.proposals:
                raise RuntimeError("Lift loop ended without a prediction")
            result = {**monitor.report(), "stop": "course deadline"}
        result["policy_angle_offset_deg"] = self.correction[:5].tolist()
        return result


def main():
    from scservo_sdk import PacketHandler, PortHandler

    from so101.config import compose_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fitted",
        action="store_true",
        help="Use the current home_right policy angle calibration on stationary inputs",
    )
    args = parser.parse_args()
    cv.setNumThreads(2)
    ref = validate()
    with ExitStack() as stack:
        p, bus = PortHandler(PORT), PacketHandler(0)
        if not p.setBaudRate(1_000_000):
            raise OSError("USB port unavailable")
        stack.callback(p.closePort)
        verify(bus, p, ref)
        monitor = OutputMonitor(lambda: positions(bus, p))
        monitor.get_observation()
        correction = None
        if args.fitted:
            correction = home_correction(PROFILE, monitor.start)
        top = phone.IPhone("iPhone Camera")
        stack.callback(top.close)
        reg = check_phone(top)
        if phone.cameras().count(DEVICE) != 1:
            raise RuntimeError("USB wrist camera unavailable")
        wrist = phone.LocalVideo(DEVICE, 640, 480, "uyvy422")
        stack.callback(wrist.close)
        cameras = Cameras(top, wrist, reg, front_map(compose_run("lift_env").setup))
        if check_pair(cameras) != (5, 5):
            raise RuntimeError("Need red on the Lift target and visible at the wrist in all five pairs")
        result = LiveInputs(cameras, correction=correction).check_loop(monitor)
        verify(bus, p, ref)
        monitor.get_observation()
        result["end_ticks"] = monitor.sample()
    print(json.dumps(result))
    with NamedTemporaryFile(
        "w", dir=SNAPSHOT.parent, prefix="live-inputs-", suffix=".json", delete=False
    ) as report:
        json.dump(result, report, indent=2)
        print(report.name)


if __name__ == "__main__":
    main()
