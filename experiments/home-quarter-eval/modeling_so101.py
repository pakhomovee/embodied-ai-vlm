"""SO-101 Home Copy inference actor with causal motor history."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class MotorHistory(nn.Module):
    """One shared encoder. Only observable signals, no simulator settings."""
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(20, 64)
        self.norm = nn.LayerNorm(64)
        self.project = nn.Linear(64, 192)
        self.gate = nn.Parameter(torch.zeros(()))
        self.bias_head = nn.Linear(64, 5)
        self.delay_head = nn.Linear(64, 5)

    def forward(self, pairs):
        # [B,A,16,11] with (issued_{i-1}, measured_i, valid_i), ending at t.
        n, arms = pairs.shape[:2]
        h = pairs.reshape(n * arms, 16, 11).float()
        u, q, valid = h[..., :5], h[..., 5:10], h[..., 10:] > .5
        diffs = torch.diff(h[..., :10],dim=1,prepend=h[:, :1, :10])
        diffs = diffs * torch.cat((valid[:, :1],valid[:, :-1]),1)
        # An invertible encoding of the paired positions, with errors in degrees.
        features = torch.cat((u / 90., (q-u) / 5., diffs / 3.),dim=-1)
        z = features.new_zeros((n * arms,64))
        for i in range(16):
            z = torch.where(valid[:,i], self.cell(features[:,i],z), z)
        z = self.norm(z).reshape(n, arms, 64)
        res = self.project(z).float() * self.gate
        res = res * valid[:, -1].reshape(n,arms,1)
        return res, z


class MultitaskPolicy(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-3])
        self.project = nn.Conv2d(256, 192, 1)
        self.state = nn.Sequential(nn.Linear(13, 192), nn.GELU(), nn.Linear(192, 192))
        self.task = nn.Embedding(3, 192)
        self.arm = nn.Parameter(torch.randn(2, 192) * 0.02)
        self.camera = nn.Parameter(torch.randn(3, 192) * 0.02)
        self.space = nn.Parameter(torch.randn(108, 192) * 0.02)
        self.time = nn.Parameter(torch.randn(4, 192) * 0.02)
        self.future = nn.Parameter(torch.randn(30, 192) * 0.02)
        opts = {
            "d_model": 192,
            "nhead": 6,
            "dim_feedforward": 768,
            "activation": "gelu",
            "batch_first": True,
            "norm_first": True,
            "dropout": 0.1,
        }
        self.fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**opts),
            2,
            norm=nn.LayerNorm(192),
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**opts), 3, norm=nn.LayerNorm(192)
        )
        self.actions = nn.Linear(192, 6)
        self.location = nn.Linear(192, 2)
        self.grasp = nn.Linear(192, 2)
        for block in (self.fusion, self.decoder):
            for param in block.parameters():
                if param.ndim > 1:
                    nn.init.xavier_uniform_(param)
        nn.init.normal_(self.task.weight, std=0.02)
        nn.init.normal_(self.actions.weight, std=0.001)
        nn.init.zeros_(self.actions.bias)
        # Bounds from the frozen trainer configuration, also saved as buffers.
        low, high = torch.tensor([-109.99, -100, -96.82, -94.99, -157.2, 0]), torch.tensor([109.99, 100, 96.82, 94.99, 162.78, 100])
        self.register_buffer("mid", (low + high) / 2)
        self.register_buffer("scale", (high - low) / 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]) * 255)
        self.register_buffer("inv_std", 1 / (torch.tensor([0.229, 0.224, 0.225]) * 255))
        self.register_buffer(
            "weights", torch.tensor([4.0] * 5 + [2.0] * 5 + [1.0] * 20)
        )
        y, x = torch.meshgrid(
            (torch.arange(9) + 0.5) / 9, (torch.arange(12) + 0.5) / 12, indexing="ij"
        )
        self.register_buffer("grid", torch.stack((x.flatten(), y.flatten()), 1))

        self.motor = MotorHistory()

    def initialize_actor(self, source):
        result = self.load_state_dict(source, strict=False)
        expected = {'motor.'+key for key in self.motor.state_dict()}
        if set(result.missing_keys)!=expected or result.unexpected_keys:
            raise ValueError(result)
        assert self.motor.gate.item()==0
        return self

    def images(self, rgb):
        # Channels-last RGB [batch, (time), view, height, width, 3].
        x = (rgb.reshape(-1, 144, 192, 3).float() - self.mean) * self.inv_std
        features = self.project(self.backbone(x.permute(0, 3, 1, 2)))
        return features.permute(0, 2, 3, 1).reshape(*rgb.shape[:-3], 108, 192)

    def decode(self, features, states, task, *, aux=True, motor=None):
        n, _, arms, _ = states.shape
        if motor is None:
            if states.size(-1) == 7:
                motor = states.new_zeros((n,arms,16,11))
            else:
                motor = states[:, -1, :, 7:].reshape(n, arms, 16, 11)
                states = states[..., :7].contiguous()
        cameras = self.camera if arms == 2 else self.camera[::2]
        limbs = self.arm[-arms:]
        tag = self.task(task)
        time = self.time[:, None, :]
        vision = features + (cameras[:, None, :] + self.space + time[:, None]).to(
            features.dtype
        )
        q = (states[..., :6] - self.mid) / self.scale
        dq = torch.diff(q, dim=1, prepend=q[:, :1]) * 6
        prop = self.state(torch.cat((q, dq, states[..., 6:]), -1)) + limbs + time
        residual, z = self.motor(motor)
        prop = torch.cat((prop[:, :-1], prop[:, -1:] + residual[:, None]), dim=1)
        memory = self.fusion(
            torch.cat(
                (
                    vision.flatten(1, 3),
                    prop.flatten(1, 2).to(features.dtype),
                    tag[:, None].to(features.dtype),
                ),
                1,
            )
        )
        query = (self.future[:, None] + limbs).flatten(0, 1) + tag[:, None]
        out = (
            self.actions(self.decoder(query.to(features.dtype), memory))
            .float()
            .reshape(n, 30, arms, 6)
        )
        decoded = states[:, None, -1, :, :5] + self.scale[:5] * out[..., :5]
        pred = torch.cat((decoded, out[..., 5:]), -1)
        if not aux:
            return pred
        last = memory[:, : -(arms * 4 + 1)].reshape(n, 4, arms + 1, 108, 192)[:, -1]
        xy = (
            torch.softmax(self.location(last).float(), dim=2).transpose(-1, -2)
            @ self.grid
        )
        grasp = self.grasp(memory[:, -arms - 1 : -1]).float()
        return pred, xy, grasp, self.motor.bias_head(z).float(), self.motor.delay_head(z).float().mean(1)

    def forward(self, rgb, states, task, motor=None):
        return self.decode(self.images(rgb), states, task, motor=motor)

def load_policy(directory=None, *, device="cpu"):
    """Strictly load this repository's Safetensors file for inference."""
    from pathlib import Path
    from safetensors.torch import load_file

    root = Path(directory) if directory is not None else Path(__file__).resolve().parent
    model = MultitaskPolicy(pretrained=False)
    model.load_state_dict(load_file(str(root / "model.safetensors"), device="cpu"), strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)
