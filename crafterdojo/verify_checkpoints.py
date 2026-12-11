"""Load the six released checkpoints and count model parameters."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from crafterdojo.agent.steve1.conditional_agent import CrafterConditionalAgent
from crafterdojo.agent.vpt.crafter_rl_agent import CrafterRLAgent
from crafterdojo.common.checkpoint import load_state_dict
from crafterdojo.model.crafterclip import CRAFTER_MINECLIP_CONFIG, MineCLIP
from crafterdojo.model.steve1.config import PRIOR_INFO
from crafterdojo.model.steve1.data.text_alignment.vae import TranslatorVAE
from crafterdojo.model.vpt.config import load_model_parameters


CHECKPOINTS = (
    "vpt/tiny.safetensors",
    "vpt/base.safetensors",
    "vpt/large.safetensors",
    "crafterclip/crafterclip.safetensors",
    "steve1/steve1.safetensors",
    "steve1/steve1_prior.safetensors",
)


def build_model(path: Path, model_dir: Path):
    if path.parent.name == "crafterclip":
        config = CRAFTER_MINECLIP_CONFIG.copy()
        config.pop("ckpt")
        return MineCLIP(**config)
    if path.stem == "steve1_prior":
        return TranslatorVAE(
            input_dim=PRIOR_INFO["mineclip_dim"],
            hidden_dim=PRIOR_INFO["hidden_dim"],
            latent_dim=PRIOR_INFO["latent_dim"],
        )
    if path.stem == "steve1":
        net, head, lora = load_model_parameters(model_dir / "vpt" / "base_lora.yaml")
        net["cond_position"] = "output"
        return CrafterConditionalAgent("cpu", net, head, lora).policy
    net, head, lora = load_model_parameters(path.with_suffix(".yaml"))
    return CrafterRLAgent("cpu", net, head, lora).policy


def main():
    model_dir = Path(__file__).resolve().parent / "upstream" / "models"
    for checkpoint in CHECKPOINTS:
        path = model_dir / checkpoint
        state = load_state_dict(path)
        with safe_open(path, framework="pt") as weights:
            keys = set(weights.keys())
            aliases = json.loads((weights.metadata() or {}).get("aliases", "{}"))
        if set(state) != keys | aliases.keys():
            raise RuntimeError(f"Unexpected state dict keys in {checkpoint}")
        if any(state[alias] is not state[target] for alias, target in aliases.items()):
            raise RuntimeError(f"Shared tensors were not restored in {checkpoint}")
        if checkpoint.startswith("crafterclip/") and not aliases:
            raise RuntimeError("CrafterCLIP checkpoint is missing shared tensor metadata")
        model = build_model(path, model_dir).eval()
        model.load_state_dict(state, strict=True)
        count = sum(parameter.numel() for parameter in model.parameters())
        print(f"{checkpoint}: {count:,} parameters, {len(aliases):,} aliases restored")
        if isinstance(model, MineCLIP):
            with torch.inference_mode():
                embedding = model.encode_video(torch.zeros(1, 6, 3, 144, 144, dtype=torch.uint8))
            if embedding.shape != (1, 512) or not torch.isfinite(embedding).all():
                raise RuntimeError("Unexpected CrafterCLIP video embedding")
            print("  Six-frame video forward produced a finite (1, 512) embedding")
        del state, model


if __name__ == "__main__":
    main()
