"""Four-frame R1 policy. Batches share an arm layout, so no inactive tokens exist."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from so101.config import compose_run


class MultitaskPolicy(nn.Module):
    def __init__(self, pretrained=True):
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
        targets = compose_run("training").targets
        low, high = torch.tensor(list(targets.lower)), torch.tensor(list(targets.upper))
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

    def images(self, rgb):
        # Channels-last RGB [batch, (time), view, height, width, 3].
        x = (rgb.reshape(-1, 144, 192, 3).float() - self.mean) * self.inv_std
        features = self.project(self.backbone(x.permute(0, 3, 1, 2)))
        return features.permute(0, 2, 3, 1).reshape(*rgb.shape[:-3], 108, 192)

    def decode(self, features, states, task, *, aux=True):
        n, _, arms, _ = states.shape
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
        return pred, xy, grasp

    def forward(self, rgb, states, task):
        return self.decode(self.images(rgb), states, task)

    def losses(self, batch):
        pred, xy, grasp = self(batch["rgb"], batch["states"], batch["task"])
        target = batch["target"]
        weight = batch["mask"] * self.weights
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1)
        arm = ((pred[..., :5] - target[..., :5]) / self.scale[:5]).abs().mean((-1, -2))
        grip = F.binary_cross_entropy_with_logits(
            pred[..., 5], target[..., 5], reduction="none"
        ).mean(-1)
        vis = batch["visible"]
        loc = ((xy.float() - batch["xy"]).abs().mean(-1) * vis).sum((1, 2)) / vis.sum(
            (1, 2)
        ).clamp_min(1)
        held = F.binary_cross_entropy_with_logits(
            grasp, batch["grasp"], reduction="none"
        )
        valid = batch["object_mask"][:, None]
        held = (held * valid).sum((1, 2)) / (valid.sum((1, 2)) * grasp.size(1))
        return torch.stack(
            ((weight * arm).sum(1), (weight * grip).sum(1), loc, held), 1
        )
