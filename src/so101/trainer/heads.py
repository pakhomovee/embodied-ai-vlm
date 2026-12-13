"""Training-only ACT posterior and optional spatial supervision. Never exported."""
import torch
from torch import nn
from torch.nn import functional as F

from so101.policy.actor import transformer_encoder


class Posterior(nn.Module):
    def __init__(self, model):
        super().__init__()
        h, act = model["hidden"], model["act"]
        self.cls = nn.Parameter(torch.randn(1, 1, h) * .02)
        self.position = nn.Parameter(torch.randn(1, model["horizon"] + 2, h) * .02)
        self.state = nn.Linear(6, h)
        self.action = nn.Linear(6, h)
        self.encoder = transformer_encoder(h, model["heads"], model["dropout"], act["posterior_layers"])
        self.params = nn.Linear(h, 2 * act["latent_dim"])

    def forward(self, state, actions, mask):
        prefix = self.cls.expand(len(state), -1, -1)
        seq = torch.cat((prefix, self.state(state)[:, None], self.action(actions)), dim=1)
        padding = F.pad(~mask, (2, 0), value=False)
        out = self.encoder(seq + self.position, src_key_padding_mask=padding)
        mu, logvar = self.params(out[:, 0]).chunk(2, dim=-1)
        variance = logvar.exp()
        kl = .5 * (mu.square() + variance - logvar - 1).sum(-1).mean()
        sample = mu + torch.randn_like(mu) * (.5 * logvar).exp()
        return sample, kl, variance.mean()


def soft_coordinates(heatmaps):
    h, w = heatmaps.shape[-2:]
    y, x = torch.meshgrid(*[(torch.arange(n, device=heatmaps.device) + .5) / n for n in (h, w)], indexing="ij")
    return heatmaps.flatten(2).softmax(-1) @ torch.stack((x, y), -1).reshape(-1, 2)


class AuxiliaryHeads(nn.Module):
    def __init__(self, hidden, task):
        super().__init__()
        stack = task == "stack"
        self.front = nn.Conv2d(hidden, 2 if stack else 1, 1)
        self.wrist = nn.Conv2d(hidden, 1, 1)
        self.classifier = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        if stack:
            self.alignment = nn.Sequential(nn.Linear(2 * hidden + 6, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, maps, fused, labels):
        predictions = torch.cat((soft_coordinates(self.front(maps[:, 0])),
                                 soft_coordinates(self.wrist(maps[:, 1]))), dim=1)
        error = (predictions - labels["xy"]).abs().mean(-1)
        valid = labels["visible"]
        terms = {}
        for name, sl in (("front", slice(None, -1)), ("wrist", slice(-1, None))):
            terms[name] = (error[:, sl] * valid[:, sl]).sum() / valid[:, sl].sum().clamp(min=1)
        output = self.classifier(fused)
        terms["grasp"] = F.binary_cross_entropy_with_logits(output[:, 0], labels["grasp"])
        if "alignment" in labels:
            visual = torch.cat((maps.mean((-1, -2)).flatten(1), predictions.flatten(1)), dim=-1)
            terms["alignment"] = F.l1_loss(self.alignment(visual), labels["alignment"])
        return terms


def training_heads(model, task, auxiliary):
    heads = nn.ModuleDict()
    if model.get("act", {}).get("use_vae"):
        heads["posterior"] = Posterior(model)
    if auxiliary.enabled:
        heads["auxiliary"] = AuxiliaryHeads(model["hidden"], task)
    return heads
