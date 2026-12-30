"""Compact RGB actor and portable checkpoint format."""
from collections import deque
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from so101.actuator.targets import JOINTS, JointTargets
from .chunks import LINEAR_ARM, ActionCodec, TemporalEnsemble
from .observation import ObservationHistory, PROMPTS, VIEWS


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


def transformer_encoder(hidden, heads, dropout, layers):
    layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    module = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False)
    for param in module.parameters():
        if param.ndim > 1:
            nn.init.xavier_uniform_(param)
    return module


def spatial_positions(h, w, hidden):
    if hidden % 4:
        raise ValueError("ACT hidden size must be divisible by 4")
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    freq = 10000 ** (-torch.arange(hidden // 4).float() * 4 / hidden)
    angles = torch.stack((y, x), dim=-1)[..., None] * freq
    return torch.cat((angles.sin(), angles.cos()), dim=-1).reshape(1, 1, h * w, hidden)


class ChunkActor(nn.Module):
    """Spatial chunk decoder, optionally with ACT fusion and a training-time style variable."""

    def __init__(self, width, height, horizon, execute, history_stride, hidden, heads, layers,
                 dropout, previous_command=False, imagenet_normalize=False, encoder_weights=None,
                 architecture="chunk", command_conditioning="none", action_representation="absolute",
                 temporal_ensemble=False, ensemble_coefficient=.01, intermediate_features=False,
                 act=None, statistics=None):
        super().__init__()
        if (min(width, height) < 32 or not 1 <= execute <= horizon or history_stride < 1
                or min(heads, layers, hidden) < 1 or hidden % heads):
            raise ValueError("Invalid image, chunk or transformer dimensions")
        if architecture not in ("chunk", "act") or command_conditioning not in ("full", "none", "gripper"):
            raise ValueError("Invalid architecture or conditioning")
        self.conditioning = "full" if previous_command else command_conditioning
        self.act = architecture == "act"
        self.linear_arm = action_representation in LINEAR_ARM
        if self.act and (not act or not statistics or self.conditioning != "none"
                         or action_representation != "absolute"):
            raise ValueError("ACT needs dataset statistics, current measurements and absolute actions")
        backbone = resnet18(weights=encoder_weights)
        self.encoder = nn.Sequential(*list(backbone.children())[:(-3 if intermediate_features else -2)])
        self.project = nn.Conv2d(256 if intermediate_features else 512, hidden, 1)
        stride = 16 if intermediate_features else 32
        h, w = (height + stride - 1) // stride, (width + stride - 1) // stride
        if self.act:
            self.register_buffer("position", spatial_positions(h, w, hidden))
            self.camera = nn.Parameter(torch.randn(1, 2, 1, hidden) * .02)
            self.register_buffer("qmean", torch.tensor(statistics["states"]["mean"]))
            self.register_buffer("qstd", torch.tensor(statistics["states"]["std"]))
            self.state = nn.Linear(6, hidden)
            self.style = nn.Linear(act["latent_dim"], hidden)
            self.fusion = transformer_encoder(hidden, heads, dropout, act["encoder_layers"])
            layers = act["decoder_layers"]
        else:
            self.position = nn.Parameter(torch.randn(1, 4 * h * w, hidden) * .02)
            dim = {"full": 18, "none": 12, "gripper": 13}[self.conditioning]
            self.state = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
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

    def decode(self, rgb, joints, latent=None):
        batch = rgb.shape[0]
        if self.act:
            rgb = rgb[:, -1:]
        images = (rgb.flatten(0, 2).float() / 255 - self.mean) / self.std
        maps = self.project(self.encoder(images))
        visual = maps.flatten(2).transpose(1, 2).reshape(batch, -1, maps.shape[1])
        if self.act:
            visual = (visual.reshape(batch, 2, -1, maps.shape[1]) + self.position + self.camera).flatten(1, 2)
            state = self.state((joints[:, 1] - self.qmean) / self.qstd)
            if latent is None:
                latent = state.new_zeros(batch, self.style.in_features)
            memory = self.fusion(torch.cat((state[:, None], self.style(latent)[:, None], visual), dim=1))
        else:
            state = self.state(self.joint_features(joints))
            memory = torch.cat((state[:, None], visual + self.position), dim=1)
        decoded = self.decoder(self.queries.expand(batch, -1, -1), memory)
        current_maps = maps.reshape(batch, -1, 2, *maps.shape[1:])[:, -1]
        return decoded, current_maps

    def joint_features(self, joints):
        if self.act:
            return (joints[:, 1] - self.qmean) / self.qstd
        if self.conditioning == "full":
            return joints.flatten(1)
        measured = joints[:, :2].flatten(1)
        if self.conditioning == "gripper":
            return torch.cat((measured, joints[:, -1, -1:]), dim=-1)
        return measured

    def actions(self, decoded):
        actions = self.output(decoded)
        if self.linear_arm:
            return torch.cat((actions[..., :5], actions[..., 5:].tanh()), dim=-1)
        return actions if self.act else actions.tanh()

    def predict(self, rgb, joints, latent=None):
        decoded, maps = self.decode(rgb, joints, latent)
        return self.actions(decoded), maps, decoded.mean(1)

    def forward(self, rgb, joints):
        return self.predict(rgb, joints)[0]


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

    def __init__(self, base, targets, model=None, *, standardize_features=False):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        limits = JointTargets(**targets)
        self.register_buffer("units", torch.from_numpy(2 * limits.slew / limits.span))
        self.codec = ActionCodec(limits, model or {})
        joint_features = base.state.in_features if base.act else base.state[0].in_features
        width = base.output.in_features + joint_features
        self.standardize_features = standardize_features
        layers = [FeatureStandardizer(width)] if standardize_features else []
        self.head = nn.Sequential(*layers, nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def plan(self, rgb, joints):
        decoded, _ = self.base.decode(rgb, joints)
        features = torch.cat((decoded[:, 0], self.base.joint_features(joints)), dim=-1)
        return self.codec.decode(self.base.actions(decoded), joints), features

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
    residual = isinstance(actor, ResidualActor)
    base = actor.base if residual else actor
    version = 3 if residual else 2 if isinstance(base, ChunkActor) else 1
    extra = {}
    if residual:
        extra["policy_type"] = "residual"
    if "architecture" in model_config:
        version = 3
        offsets = [0] if base.act else [-model_config["history_stride"], 0]
        extra["observation"] = dict(prompt=PROMPTS[task], rgb_views=list(VIEWS), rgb_shape=[480, 640, 3],
                                    rgb_dtype="uint8", state="right_arm", joints=list(JOINTS),
                                    offsets=offsets, previous_command=base.conditioning, control_hz=30)
        extra["normalization"] = dict(rgb_mean=base.mean.flatten().tolist(), rgb_std=base.std.flatten().tolist(),
                                      joints="physical_range", statistics=model_config.get("statistics"))
    if residual and actor.standardize_features:
        version = 4
    save_checkpoint(path, {**extra, "version": version, "task": task, "model": model_config, "targets": target_config,
                           "actor": {key: value.detach().cpu() for key, value in actor.state_dict().items()}})


def load_actor(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") not in (1, 2, 3, 4) or payload.get("task") not in PROMPTS:
        raise ValueError("Invalid SO-101 actor checkpoint")
    actor = (ChunkActor if payload["version"] >= 2 else RGBActor)(**payload["model"])
    if payload["version"] == 4 or (payload["version"] == 3 and (payload.get("policy_type") == "residual"
                                                               or "units" in payload["actor"])):
        actor = ResidualActor(actor, payload["targets"], payload["model"],
                              standardize_features=payload["version"] == 4)
    actor.load_state_dict(payload["actor"])
    return actor.to(device).eval(), payload


class InferencePolicy:
    def __init__(self, actor, task, model, targets, device):
        self.actor = actor.eval()
        self.task = task
        self.device = device
        self.history = ObservationHistory(JointTargets(**targets), (model["width"], model["height"]),
                                          model.get("history_stride", 1))
        self.codec = ActionCodec(self.history.targets, model).to(device)
        self.horizon = model.get("horizon")
        self.pending = deque()
        self.configure(model.get("execute"), model.get("temporal_ensemble", False),
                       model.get("ensemble_coefficient", .01))

    def configure(self, execute, ensemble=False, coefficient=.01):
        if execute is not None and not 1 <= execute <= (self.horizon or execute):
            raise ValueError("Execution horizon must be within prediction horizon")
        if ensemble and not self.horizon:
            raise ValueError("Temporal ensemble requires a chunk model")
        self.execute = 1 if ensemble else execute
        self.ensemble = TemporalEnsemble(self.horizon, coefficient) if ensemble else None
        self.execution = dict(execute=self.execute, temporal_ensemble=ensemble, ensemble_coefficient=coefficient,
                              horizon=self.horizon)
        self.reset()

    def reset(self):
        self.history.reset()
        self.pending.clear()
        if self.ensemble:
            self.ensemble.chunks.clear()
        self.proposal = self.chunk = None

    def observe_expert(self, observation, issued):
        """Prime causal history for an expert-prefix handoff without creating a policy plan."""
        self.history.encode(observation)
        self.history.previous_target = np.array(issued, dtype=np.float32, copy=True)

    def predict_chunk(self, inputs):
        chunk = self.actor(**inputs)
        return chunk if isinstance(self.actor, ResidualActor) else self.codec.decode(chunk, inputs["joints"])

    @torch.inference_mode()
    def get_actions(self, observation):
        if observation["prompt"] != PROMPTS[self.task]:
            raise ValueError(f"Checkpoint expects the {self.task} prompt")
        encoded = self.history.encode(observation)
        self.chunk = None
        if not self.pending:
            inputs = {key: torch.as_tensor(value, device=self.device).unsqueeze(0)
                      for key, value in encoded.items()}
            if self.execute is None:
                loc, _ = self.actor(**inputs)
                self.chunk = loc.tanh().cpu().numpy()
            else:
                self.chunk = self.predict_chunk(inputs)[0].cpu().numpy()
            if self.ensemble:
                self.pending.append(self.ensemble.push(self.chunk))
            else:
                self.pending.extend(self.chunk[:self.execute])
        self.proposal = self.pending.popleft()
        return self.history.command(self.proposal)
