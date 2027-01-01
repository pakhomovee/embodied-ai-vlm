"""Only import actor weights. Do not restore optimizer state or replay."""

import torch
from modeling_so101 import MultitaskPolicy


def model(device, checkpoint):
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(checkpoint))
    else:
        state = torch.load(
            checkpoint, weights_only=True, map_location="cpu", mmap=True
        )["model"]
    net = MultitaskPolicy(pretrained=False)
    net.load_state_dict(state, strict=True)
    return (
        net.to(device=device, memory_format=torch.channels_last)
        .eval()
        .requires_grad_(False)
    )
