"""Read SO-101 follower registers. No motor writes, configuration or calibration."""

import argparse
import json
import sys
from pathlib import Path

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STS3215 = 777


def signed(raw, bit):
    """Feetech uses a sign bit and magnitude for offsets and positions."""
    if not 0 <= raw < 2 << bit:
        raise ValueError(f"Unexpected {bit + 1}-bit register value {raw}")
    magnitude = raw & ((1 << bit) - 1)
    return -magnitude if raw & (1 << bit) else magnitude


def read_joint(packet, port, motor, *, tracking=False):
    def read(address, size):
        data, status, error = packet.readTxRx(port, motor, address, size)
        if status:
            raise OSError(f"ID {motor}, register {address}: {packet.getTxRxResult(status)}")
        if error or len(data) != size:
            raise OSError(
                f"ID {motor}, register {address}: servo error {error}, received {len(data)} bytes"
            )
        return int.from_bytes(data, "little")

    model = read(3, 2)
    if model != STS3215:
        raise ValueError(f"ID {motor} reports model {model}, expected STS3215 ({STS3215})")
    joint = {
        "id": motor,
        "model": model,
        "range_min": read(9, 2),
        "range_max": read(11, 2),
        "homing_offset": signed(read(31, 2), 11),
        "operating_mode": read(33, 1),
        "torque_enable": read(40, 1),
        "position_ticks": signed(read(56, 2), 15),
    }
    if tracking:
        # STS_SMS_SERIES_CONTROL_TABLE, raw values except sign-magnitude positions.
        joint["tracking"] = {
            "p": read(21, 1),
            "d": read(22, 1),
            "i": read(23, 1),
            "minimum_startup_force": read(24, 2),
            "cw_deadzone": read(26, 1),
            "ccw_deadzone": read(27, 1),
            "max_torque_limit": read(16, 2),
            "torque_limit": read(48, 2),
            "goal_velocity": read(46, 2),
            "goal_ticks": signed(read(42, 2), 15),
            "status": read(65, 1),
        }
    return joint


def diagnose(name, joint):
    flags = []
    lo, hi = joint["range_min"], joint["range_max"]
    if not 0 <= lo < hi <= 4095:
        flags.append("invalid range")
    elif (lo, hi) == (0, 4095) and name != "wrist_roll":
        flags.append("full range, check calibration")
    if not lo <= joint["position_ticks"] <= hi:
        flags.append("outside stored limits")
    if joint["operating_mode"] != 0:
        flags.append("unexpected operating mode")
    if joint["torque_enable"] != 0:
        flags.append("torque register nonzero")
    return flags


def inspect(port_name, *, tracking=False):
    from scservo_sdk import PacketHandler, PortHandler

    port = PortHandler(port_name)
    packet = PacketHandler(0)
    try:
        if not port.setBaudRate(1_000_000):
            raise OSError(f"Could not open {port_name}")
        return {name: read_joint(packet, port, n, tracking=tracking) for n, name in enumerate(JOINTS, 1)}
    finally:
        if port.is_open:
            port.closePort()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Explicit serial device of this follower")
    parser.add_argument(
        "--out", type=Path, help="Save a new numerical report outside the calibration cache"
    )
    parser.add_argument("--tracking", action="store_true", help="Include servo gains, dead zones, limits and stored goals")
    args = parser.parse_args()
    report = inspect(args.port, tracking=args.tracking)
    for name, joint in report.items():
        flags = diagnose(name, joint)
        print(
            name,
            joint["position_ticks"],
            "ticks",
            (joint["range_min"], joint["range_max"]),
            "offset",
            joint["homing_offset"],
            "mode",
            joint["operating_mode"],
            "torque",
            joint["torque_enable"],
            ", ".join(flags),
        )
        if args.tracking:
            print("  ", joint["tracking"])
    if args.out:
        with args.out.open("x") as stream:
            json.dump({"registers": report}, stream, indent=2)
            stream.write("\n")
    print("Sequential readings only. Joint order and physical zero positions remain unverified.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Read stopped: {error}")
