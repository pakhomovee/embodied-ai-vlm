"""Shared control loop for the standalone Lift runner and desktop console."""

RATE = 30
PROMPT = "lift the cube"
FRONT_CAM = "/dev/video4"
WRIST_CAM = "/dev/video0"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def run_lift(read_observation, predict, send, wait):
    """Run a fresh observation, inference and send before each 1/30-second sleep."""
    while True:
        observation = read_observation()
        send(predict(observation))
        wait(1 / RATE)
