"""H0 uses Hugging Face's ACT policy and processors in the isolated scripts/h0 environment."""
import json
from pathlib import Path

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STATE
import torch

from so101.actuator.targets import JointTargets
from .actor import InferencePolicy
from .observation import VIEWS


CAMERAS = tuple(f"observation.images.{v}" for v in VIEWS)


def act_config(size, device):
    width, height = size
    inputs = {key: PolicyFeature(FeatureType.VISUAL, (3, height, width)) for key in CAMERAS}
    inputs[OBS_STATE] = PolicyFeature(FeatureType.STATE, (6,))
    return ACTConfig(input_features=inputs, output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
                     device=device, push_to_hub=False)


def observations(rgb, state, device):
    """Same camera order, RGB scaling and physical joint units for training and acting."""
    images = rgb.to(device=device, dtype=torch.float32, non_blocking=True).div_(255)
    return {OBS_STATE: state, **{key: images[:, i] for i, key in enumerate(CAMERAS)}}


class ACTAdapter(torch.nn.Module):
    """Bridge the repo's normalized console interface and LeRobot's physical units."""

    def __init__(self, policy, pre, post, targets):
        super().__init__()
        self.policy, self.pre, self.post = policy, pre, post
        self.register_buffer("lower", torch.tensor(targets.lower))
        self.register_buffer("span", torch.tensor(targets.span))

    def forward(self, rgb, joints):
        # The common console executor also tracks the previous command and older images.
        # H0 conditions only on the latest measured state and current RGB pair.
        state = self.lower + self.span * (joints[:, 1] + 1) / 2
        batch = self.pre(observations(rgb[:, -1], state, state.device))
        physical = self.post(self.policy.predict_action_chunk(batch)).to(state.device)
        return 2 * (physical - self.lower) / self.span - 1


def console_policy(policy, pre, post, task, targets):
    cfg = policy.config
    if tuple(cfg.image_features) != CAMERAS or cfg.n_obs_steps != 1 or cfg.temporal_ensemble_coeff is not None:
        raise ValueError("Unexpected H0 observation or execution configuration")
    _, height, width = cfg.image_features[CAMERAS[0]].shape
    adapter = ACTAdapter(policy, pre, post, JointTargets(**targets)).to(cfg.device)
    model = dict(width=width, height=height, horizon=cfg.chunk_size, execute=cfg.n_action_steps)
    return InferencePolicy(adapter, task, model, targets, cfg.device)


def load_h0(path, device):
    path = Path(path)
    meta = json.loads((path / "so101.json").read_text())
    cfg = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    if not isinstance(cfg, ACTConfig) or meta["format"] != "so101-h0-v1":
        raise ValueError("Expected an H0 ACT bundle")
    cfg.device = str(device)
    cfg.pretrained_backbone_weights = None  # The exported checkpoint already contains the backbone.
    policy = ACTPolicy.from_pretrained(path, config=cfg, strict=True, local_files_only=True)
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(path), preprocessor_overrides={
        "device_processor": {"device": str(device)}, "normalizer_processor": {"device": str(device)}})
    return console_policy(policy, pre, post, meta["task"], meta["targets"])
