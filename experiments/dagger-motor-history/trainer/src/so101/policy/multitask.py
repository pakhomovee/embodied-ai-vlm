"""Single round-82 actor with a causal joint-command history residual."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from so101.config import compose_run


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

    def execution_loss(self, pred, batch):
        """Match the teacher at command arrival, accounting for motor bias.
        Project the required command onto absolute limits so an impossible
        target cannot push the raw prediction farther beyond the joint stop.
        No dependency on previous commands or penalty for command changes.
        """
        target = batch['target'][..., :5]
        a, offset = batch['gain'][:,None], batch['cal_offset'][:,None]
        phys = pred[..., :5].float() * a + offset
        with torch.no_grad():
            lo,hi = batch['limits'].unbind(-1)
            low = (self.mid-self.scale)[:5]
            high = (self.mid+self.scale)[:5]
            lower = torch.maximum(torch.maximum(low,low*batch['gain']+batch['cal_offset']),lo)
            upper = torch.minimum(torch.minimum(high,high*batch['gain']+batch['cal_offset']),hi)
            index = torch.arange(30,device=phys.device)[None]+batch['delay'][:,None]
            valid = (index<30) & batch['mask'].gather(1,index.clamp_max(29))
            desired = (target*a+offset).gather(1,index.clamp_max(29)[:,:,None,None].expand_as(target))
            weight = valid * self.weights
            weight = weight / weight.sum(1,keepdim=True).clamp_min(1)
            required = desired - batch['bias'][:,None]
            feasible = torch.clamp(required, min=lower[:,None], max=upper[:,None])
        diff=((phys-feasible)/self.scale[:5]).abs().mean((-1,-2))
        return (weight * diff).sum(1)

    def losses(self, batch):
        pred,xy,grasp,bhat,dlogits = self(batch['rgb'],batch['states'],batch['task'],motor=batch['motor'])
        weight = batch['mask'] * self.weights
        weight = weight / weight.sum(1,keepdim=True).clamp_min(1)
        arm = self.execution_loss(pred,batch)
        grip = F.binary_cross_entropy_with_logits(pred[...,5],batch['target'][...,5],reduction='none').mean(-1)
        vis = batch['visible']
        loc = ((xy.float()-batch['xy']).abs().mean(-1)*vis).sum((1,2))/vis.sum((1,2)).clamp_min(1)
        held = F.binary_cross_entropy_with_logits(grasp,batch['grasp'],reduction='none')
        valid = batch['object_mask'][:,None]
        held = (held*valid).sum((1,2))/(valid.sum((1,2))*grasp.size(1))
        # Do not ask the encoder to identify a hidden offset at reset.
        ready = batch['motor'][:,0,:,10].sum(1)>=5
        bias = (bhat-batch['bias']/5.).abs().mean((1,2))*ready
        lag = F.cross_entropy(dlogits,batch['delay'],reduction='none')*ready
        return torch.stack((arm,(weight*grip).sum(1),loc,held,bias,lag),dim=1)
