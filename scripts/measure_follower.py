"""Record manual SO-101 joint motion. Reads only, without invoking robot.connect()."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

if __package__:
    from .inspect_follower import JOINTS, read_joint, signed
else:
    from inspect_follower import JOINTS, read_joint, signed

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from console.mt06_b.arm_limits import LIMITS

ORIGINAL_SNAPSHOT = ROOT / "output/mt01-wrist/follower-before-calibration.json"
SNAPSHOT = ROOT / "output/mt01-wrist/manual-check/post-calibration-readback.json"
# Existing home hold clearance from the stored stops, shared with the read-only displays.
START_MARGIN_TICKS = LIMITS.lift.stop_margin_ticks


def verify(packet, port, reference):
    for i, name in enumerate(JOINTS, 1):
        joint = read_joint(packet, port, i)
        if joint["torque_enable"] or joint["operating_mode"]:
            raise ValueError(f"Stop manual movement. Check torque and mode on ID {i}")
        for field in ("id", "model", "homing_offset", "range_min", "range_max"):
            if joint[field] != reference[name][field]:
                raise ValueError(f"Different {field} on {name}. Check the arm and snapshot.")


def positions(packet, port):
    values = []
    for i in range(1, 7):
        for address, size in ((40, 1), (56, 2)):
            data, status, error = packet.readTxRx(port, i, address, size)
            if status or error or len(data) != size:
                raise OSError(f"Read failed at ID {i}, register {address}, status {status}, error {error}")
            value = int.from_bytes(data, "little")
            if address == 40 and value:
                raise ValueError(f"Stop manual movement. ID {i} reports torque enabled")
        ticks = signed(value, 15)
        if not 0 <= ticks <= 4095:
            raise ValueError(f"ID {i} outside single-turn range at {ticks}. Check its offset")
        values.append(ticks)
    return values


def collect(packet, port, output, duration, reference, *, timestamps=False):
    verify(packet, port, reference)
    start = time.monotonic()
    previous = None
    with output.open("x", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "read_ms", *JOINTS] + (["unix_s"] if timestamps else []))
        next_report = 0.0
        while time.monotonic() - start < duration:
            t = time.monotonic()
            wall = time.time() if timestamps else None
            values = positions(packet, port)
            now = time.monotonic()
            if previous is not None:
                for name, a, b in zip(JOINTS, previous, values, strict=True):
                    if abs(a - b) >= 2048:
                        raise ValueError(f"Discontinuous {name} reading. Stop and check encoder wrap.")
            row = [round(now - start, 4), round((now - t) * 1000, 2), *values]
            if timestamps:
                row.append(round(wall + (now - t) / 2, 4))
            writer.writerow(row)
            previous = values
            if now - start >= next_report:
                print(round(now - start, 1), values, flush=True)
                next_report = now - start + 15
            time.sleep(max(0, 0.06 - (now - t)))
    verify(packet, port, reference)


def main():
    from scservo_sdk import PacketHandler, PortHandler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument(
        "--timestamps", action="store_true", help="Append Unix time for side photo matching"
    )
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    reference = json.loads(args.snapshot.read_text())["registers"]
    port = PortHandler(args.port)
    try:
        if not port.setBaudRate(1_000_000):
            raise OSError(f"Cannot open {args.port}")
        collect(PacketHandler(0), port, args.out, args.seconds, reference, timestamps=args.timestamps)
    finally:
        if port.is_open:
            port.closePort()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped sampling")
    except (OSError, ValueError) as error:
        sys.exit(f"Sampling stopped. {error}")
