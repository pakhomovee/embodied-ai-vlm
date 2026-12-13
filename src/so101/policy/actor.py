"""Compact RGB actor and portable checkpoint format."""
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from so101.actuator.targets import JointTargets
from .observation import ObservationHistory, PROMPTS


class RGBActor(nn.Module):
    def __init__(self, width, height, min_scale, max_scale, initial_scale, *,
                 imagenet_normalize=False, encoder_weights=None):
        super().__init__()
        if min(width, height) < 32 or not 0 < min_scale < initial_scale < max_scale:
            raise ValueError("Invalid actor dimensions or exploration scale")
        self.encoder = resnet18(weights=encoder_weights)
        self.encoder.fc = nn.Identity()
        preprocessing = ResNet18_Weights.IMAGENET1K_V1.transforms() if imagenet_normalize else None
        mean = torch.tensor(preprocessing.mean).view(1, 3, 1, 1) if preprocessing else None
        std = torch.tensor(preprocessing.std).view(1, 3, 1, 1) if preprocessing else None
        # The checkpoint's model configuration determines these constants.
        self.register_buffer("rgb_mean", mean, persistent=False)
        self.register_buffer("rgb_std", std, persistent=False)
        self.image_projection = nn.Linear(512, 96)
        self.state_projection = nn.Sequential(nn.Linear(18, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(4 * 96 + 64, 128), nn.ReLU(), nn.Linear(128, 6))
        self.log_scale = nn.Parameter(torch.full((6,), float(np.log(initial_scale))))
        self.log_min, self.log_max = np.log([min_scale, max_scale])

    def forward(self, rgb, joints):
        batch, times, views, channels, height, width = rgb.shape
        images = rgb.reshape(-1, channels, height, width).float()
        if self.rgb_mean is None:
            images = images.div(127.5).sub(1)
        else:
            images = (images.div(255) - self.rgb_mean) / self.rgb_std
        visual = self.image_projection(self.encoder(images)).reshape(batch, times * views * 96)
        proprio = self.state_projection(joints.flatten(1))
        loc = self.head(torch.cat((visual, proprio), dim=1))
        scale = self.log_scale.clamp(self.log_min, self.log_max).exp().expand_as(loc)
        return loc, scale


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_actor(path, actor, task, model_config, target_config):
    save_checkpoint(path, {"version": 1, "task": task, "model": model_config, "targets": target_config,
                           "actor": {key: value.detach().cpu() for key, value in actor.state_dict().items()}})


def load_actor(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1 or payload.get("task") not in PROMPTS:
        raise ValueError("Invalid SO-101 actor checkpoint")
    actor = RGBActor(**payload["model"])
    actor.load_state_dict(payload["actor"])
    return actor.to(device).eval(), payload


class InferencePolicy:
    def __init__(self, actor, task, model, targets, device):
        self.actor = actor.eval()
        self.task = task
        self.device = device
        self.history = ObservationHistory(JointTargets(**targets), (model["width"], model["height"]))

    def reset(self):
        self.history.reset()

    @torch.inference_mode()
    def get_actions(self, observation):
        if observation["prompt"] != PROMPTS[self.task]:
            raise ValueError(f"Checkpoint expects the {self.task} prompt")
        encoded = self.history.encode(observation)
        inputs = {key: torch.as_tensor(value, device=self.device).unsqueeze(0)
                  for key, value in encoded.items()}
        loc, _ = self.actor(**inputs)
        return self.history.command(loc[0].tanh().cpu().numpy())
