"""Read calibrated SO-101 leader positions from a Feetech STS serial bus."""
from contextlib import contextmanager
import json


class LeaderReader:
    def __init__(self, port, packet, calibration, names):
        self.port = port
        self.packet = packet
        self.motors = {name: calibration[name] for name in names}
        self.ids = [motor["id"] for motor in self.motors.values()]
        if len(set(self.ids)) != len(names) or not all(0 <= i < 254 for i in self.ids):
            raise ValueError("Leader calibration requires a distinct servo ID for each joint")
        for motor in self.motors.values():
            if motor["range_min"] >= motor["range_max"] or motor["drive_mode"] not in (0, 1):
                raise ValueError("Invalid joint range or direction in leader calibration")

    def _read_positions(self):
        from scservo_sdk import COMM_RX_CORRUPT, COMM_RX_TIMEOUT

        # A broadcast requests one two-byte position per servo. readRx(id)
        # discards replies from other IDs while waiting for the specified one.
        for _ in range(3):
            self.port.ser.reset_input_buffer()
            status = self.packet.syncReadTx(self.port, 56, 2, self.ids, len(self.ids))
            if status:
                raise OSError(self.packet.getTxRxResult(status))
            self.port.setPacketTimeoutMillis(50)
            positions = {}
            for _motor in self.ids:
                frame, status = self.packet.rxPacket(self.port)
                if status in (COMM_RX_TIMEOUT, COMM_RX_CORRUPT):
                    break
                if status:
                    raise OSError(self.packet.getTxRxResult(status))
                servo_id, error = frame[2], frame[4]
                if error:
                    raise OSError(f"Servo {servo_id}: {self.packet.getRxPacketError(error)}")
                if len(frame) != 8 or servo_id not in self.ids or servo_id in positions:
                    break
                positions[servo_id] = frame[5:7]
            if len(positions) == len(self.ids):
                return positions
        missing = sorted(set(self.ids) - positions.keys())
        raise OSError(f"Incomplete USB replies after 3 reads (missing IDs {missing})")

    def get_action(self):
        # STS3215 Present_Position is a signed-magnitude little-endian word at address 56.
        if not self.port.is_open and not self.port.openPort():
            raise OSError("Could not open the leader serial port")
        try:
            positions = self._read_positions()
            readings = {}
            for name, motor in self.motors.items():
                data = positions[motor["id"]]
                raw = int.from_bytes(data, "little")
                ticks = -(raw & 0x7fff) if raw & 0x8000 else raw
                lo, hi = motor["range_min"], motor["range_max"]
                if name == "gripper":
                    value = 100 * (min(hi, max(lo, ticks)) - lo) / (hi - lo)
                    value = 100 - value if motor["drive_mode"] else value
                else:
                    value = (ticks - (lo + hi) / 2) * 360 / 4095
                    value = -value if motor["drive_mode"] else value
                readings[name + ".pos"] = value
            return readings
        except OSError:
            self.port.closePort()
            self.port.is_using = False
            raise


@contextmanager
def open_leader(port_name, calibration_file, names):
    try:
        from scservo_sdk import PacketHandler, PortHandler
    except ImportError as exc:
        raise RuntimeError("Run with uv run --locked --extra leader for SO-101 input") from exc
    calibration = json.loads(calibration_file.read_text())
    port = PortHandler(port_name)
    reader = LeaderReader(port, PacketHandler(0), calibration, names)
    try:
        reader.get_action()  # Check all six servos before opening a recording.
        yield reader
    finally:
        if port.is_open:
            port.closePort()
