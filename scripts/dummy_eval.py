"""Course console entry point for the trained Lift and Stack checkpoints."""
import os
from dataclasses import dataclass
from pathlib import Path

from so101.policy.actor import InferencePolicy, load_actor
from so101.policy.observation import PROMPTS
from so101.utils.device import pick_device


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def enable_normalized(self):
        raise ValueError("These checkpoints require degrees. Pass --no-normalized or uncheck Normalized.")

    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("This checkpoint package supports Lift and Stack")
        self.directory = Path(os.environ.get("SO101_POLICY_DIR", Path(__file__).parent))
        requested = os.environ.get("SO101_POLICY_DEVICE")
        self.device = pick_device([requested]) if requested else pick_device()
        self.policy = None

    def reset(self):
        if self.policy is not None:
            self.policy.reset()

    def get_actions(self, observation):
        # Published v3 Lift collections used the course dataset's wording.
        if observation["prompt"] == "lift up the red cube":
            observation = {**observation, "prompt": PROMPTS["lift"]}
        task = next((name for name, prompt in PROMPTS.items() if prompt == observation["prompt"]), None)
        if task is None:
            raise ValueError(f"Unrecognized task prompt: {observation['prompt']!r}")
        if self.policy is None or self.policy.task != task:
            actor, checkpoint = load_actor(self.directory / f"{task}.pt", self.device)
            if checkpoint["task"] != task:
                raise ValueError(f"Wrong task in {task}.pt")
            self.policy = InferencePolicy(actor, task, checkpoint["model"], checkpoint["targets"], self.device)
        return self.policy.get_actions(observation)
