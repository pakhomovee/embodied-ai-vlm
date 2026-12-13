"""Compact RGB actor and portable checkpoint format."""
from collections import deque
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


class ChunkActor(nn.Module):
    """Deterministic action decoder with one learned query per future control step."""

    def __init__(self, width, height, horizon, execute, history_stride, previous_command,
                 hidden, heads, layers, dropout, imagenet_normalize=False, encoder_weights=None):
        super().__init__()
        if (min(width, height) < 32 or not 1 <= execute <= horizon or history_stride < 1
                or min(heads, layers, hidden) < 1 or hidden % heads):
            raise ValueError("Invalid image, chunk or transformer dimensions")
        self.previous_command = previous_command
        backbone = resnet18(weights=encoder_weights)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.project = nn.Conv2d(512, hidden, 1)
        # ResNet downsamples by 32 with rounding up. Preserve every spatial location.
        tokens = 4 * ((height + 31) // 32) * ((width + 31) // 32)
        self.position = nn.Parameter(torch.randn(1, tokens, hidden) * .02)
        self.state = nn.Sequential(nn.Linear(18 if previous_command else 12, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden))
        self.queries = nn.Parameter(torch.randn(1, horizon, hidden) * .1)
        layer = nn.TransformerDecoderLayer(hidden, heads, hidden * 4, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(hidden))
        for param in self.decoder.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
        self.output = nn.Linear(hidden, 6)
        preprocess = ResNet18_Weights.IMAGENET1K_V1.transforms()
        mean = preprocess.mean if imagenet_normalize else [.5] * 3
        std = preprocess.std if imagenet_normalize else [.5] * 3
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def decode(self, rgb, joints):
        batch = rgb.shape[0]
        images = (rgb.flatten(0, 2).float() / 255 - self.mean) / self.std
        visual = self.project(self.encoder(images)).flatten(2).transpose(1, 2)
        visual = visual.reshape(batch, -1, visual.shape[-1]) + self.position
        measured = joints if self.previous_command else joints[:, :2]
        state = self.state(measured.flatten(1)).unsqueeze(1)
        memory = torch.cat((state, visual), dim=1)
        return self.decoder(self.queries.expand(batch, -1, -1), memory)

    def forward(self, rgb, joints):
        return self.output(self.decode(rgb, joints)).tanh()


class FeatureStandardizer(nn.Module):
    """Fixed statistics from the initial rollout, shared by training and inference."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    @torch.no_grad()
    def fit(self, features):
        std, mean = torch.std_mean(features, dim=0, unbiased=False)
        self.center.copy_(mean)
        self.scale.copy_(std.clamp_min(1e-3))

    def forward(self, features):
        return ((features - self.center) / self.scale).clamp(-5, 5)


class ResidualActor(nn.Module):
    """One correction in joint slew units shared by all proposals in a decision."""

    def __init__(self, base, targets, *, standardize_features=False):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        limits = JointTargets(**targets)
        self.register_buffer("units", torch.from_numpy(2 * limits.slew / limits.span))
        joint_features = 18 if base.previous_command else 12
        width = base.output.in_features + joint_features
        self.standardize_features = standardize_features
        layers = [FeatureStandardizer(width)] if standardize_features else []
        self.head = nn.Sequential(*layers, nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def plan(self, rgb, joints):
        decoded = self.base.decode(rgb, joints)
        measured = joints if self.base.previous_command else joints[:, :2]
        features = torch.cat((decoded[:, 0], measured.flatten(1)), dim=-1)
        return self.base.output(decoded).tanh(), features

    def correct(self, proposals, residual):
        return proposals + (residual * self.units).unsqueeze(1)

    def forward(self, rgb, joints):
        proposals, features = self.plan(rgb, joints)
        return self.correct(proposals, self.head(features))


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
    if isinstance(actor, ResidualActor):
        version = 4 if actor.standardize_features else 3
    else:
        version = 2 if isinstance(actor, ChunkActor) else 1
    save_checkpoint(path, {"version": version, "task": task, "model": model_config, "targets": target_config,
                           "actor": {key: value.detach().cpu() for key, value in actor.state_dict().items()}})


def load_actor(path, device, *, freeze=False):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") not in (1, 2, 3, 4) or payload.get("task") not in PROMPTS:
        raise ValueError("Invalid SO-101 actor checkpoint")
    actor = (ChunkActor if payload["version"] >= 2 else RGBActor)(**payload["model"])
    if payload["version"] in (3, 4):
        actor = ResidualActor(actor, payload["targets"], standardize_features=payload["version"] == 4)
    actor.load_state_dict(payload["actor"])
    if freeze:
        # Align the standalone decoder with the frozen base inside ResidualActor.
        # CUDA dispatch can depend on requires_grad even in inference mode.
        actor.requires_grad_(False)
    return actor.to(device).eval(), payload


class InferencePolicy:
    def __init__(self, actor, task, model, targets, device):
        self.actor = actor.eval()
        self.task = task
        self.device = device
        self.history = ObservationHistory(JointTargets(**targets), (model["width"], model["height"]),
                                          model.get("history_stride", 1))
        self.execute = model.get("execute")
        self.pending = deque()

    def reset(self):
        self.history.reset()
        self.pending.clear()

    @torch.inference_mode()
    def get_actions(self, observation):
        if observation["prompt"] != PROMPTS[self.task]:
            raise ValueError(f"Checkpoint expects the {self.task} prompt")
        encoded = self.history.encode(observation)
        if self.pending:
            return self.history.command(self.pending.popleft())
        inputs = {key: torch.as_tensor(value, device=self.device).unsqueeze(0)
                  for key, value in encoded.items()}
        if self.execute is not None:
            self.pending.extend(self.actor(**inputs)[0, :self.execute].cpu().numpy())
            return self.history.command(self.pending.popleft())
        loc, _ = self.actor(**inputs)
        return self.history.command(loc[0].tanh().cpu().numpy())
