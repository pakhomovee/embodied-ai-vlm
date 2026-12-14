"""One shared approach and pickup initialization for both D7 fine-tunes."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.models import ResNet18_Weights

from so101.actuator.targets import JointTargets
from so101.data.demonstrations import DemonstrationDataset, split_demos
from so101.data.lerobot_demos import load_sim_demos
from so101.data.lerobot_download import verify_bc_release
from so101.data.segments import file_hash
from so101.policy.actor import ChunkActor, save_checkpoint
from so101.policy.chunks import ActionCodec
from .runtime import digest, write_json


def acquisition_prefix(demo):
    """Include the milestone command, excluding all later transport and hold actions."""
    meta = demo.metadata
    tick = meta["first_pickup_tick"]
    end = len(demo.actions)
    if tick:
        substeps = meta["config"]["setup"]["scene"]["physics_hz"] // meta["config"]["control_hz"]
        end = (tick - 1) // substeps + 1
    if meta["task"] == "lift":
        end = min(end, meta["crossing_step"])
    elif not tick:
        raise ValueError("Stack acquisition requires a physics-confirmed pickup")
    if not 0 < end <= len(demo.actions):
        raise ValueError("Invalid acquisition milestone")
    return replace(demo, actions=demo.actions[:end], states=demo.states[:end],
                   metadata=dict(meta, steps=end, phases=meta["phases"][:end]))


class BalancedAcquisition:
    """Equal task shares per update. Group consecutive draws to reuse decoded videos."""
    def __init__(self, datasets, batch_size, steps, seed):
        if batch_size < 2 or batch_size % 2 or steps < 1:
            raise ValueError("Use an even batch size and positive update budget")
        self.datasets, self.half, self.steps, self.seed = datasets, batch_size // 2, steps, seed
        self.epoch = 1

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        for i in range(self.steps):
            if i % 8 == 0:
                pools = []
                base = 0
                for ds in self.datasets:
                    # Choose clips proportional to length, then sample starts uniformly.
                    picked = torch.multinomial(torch.tensor(np.diff(ds.episode_offsets), dtype=torch.float),
                                               4, replacement=True, generator=rng)
                    pools.append([(base + ds.episode_offsets[j], base + ds.episode_offsets[j+1]) for j in picked.tolist()])
                    base += len(ds)
            batch = []
            for pool in pools:
                for j in torch.randint(len(pool), (self.half,), generator=rng).tolist():
                    batch.append(torch.randint(*pool[j], (1,), generator=rng).item())
            yield batch


def initialize(actor, path, model, targets, checksums):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = payload["spec"]
    if (spec["model"] != dict(model, command_conditioning="none") or spec["targets"] != targets
            or spec["checksums"] != checksums or spec["tasks"] != ["lift", "stack"]
            or spec["split_seed"] != 42 or payload["epoch"] != spec["epochs"]):
        raise ValueError("Incompatible or unfinished acquisition pretraining")
    state = payload["actor"]
    if actor.conditioning == "full":
        # q(t-5), q(t), previous target. Preserve the pretrained function exactly.
        state["state.0.weight"] = torch.nn.functional.pad(state["state.0.weight"], (0, 6))
    actor.load_state_dict(state)


def pretrain(root, output, settings, device, seed, epochs, steps):
    from .bc import epoch
    if epochs < 1 or settings.bc.split_seed != 42 or settings.bc.validation_fraction != .2:
        raise ValueError("Use positive epochs and the frozen split")
    tasks = ["lift", "stack"]
    verify_bc_release(root, tasks)
    target_config = OmegaConf.to_container(settings.targets, resolve=True)
    targets = JointTargets(**target_config)
    model = dict(architecture="chunk", width=settings.model.width, height=settings.model.height,
                 imagenet_normalize=settings.bc.pretrained_encoder,
                 **OmegaConf.to_container(settings.chunk, resolve=True))
    model.update(command_conditioning="none", previous_command=False, action_representation="absolute")
    datasets, lineage = [], {}
    for task in tasks:
        demos = load_sim_demos(root / "sim" / task, task, targets)
        train, _ = split_demos(demos, .2, 42)
        prefixes = [acquisition_prefix(d) for d in train if not d.metadata.get("excluded_reason")]
        lineage[task] = {d.directory.name: len(d.actions) for d in prefixes}
        datasets.append(DemonstrationDataset(prefixes, targets, (model["width"], model["height"]), augment=True,
                                             horizon=model["horizon"], history_stride=model["history_stride"]))
    spec = dict(tasks=tasks, split_seed=42, prefixes=lineage, model=model, targets=target_config,
                checksums=file_hash(root / "SHA256SUMS"), epochs=epochs, steps=steps, seed=seed,
                settings=OmegaConf.to_container(settings, resolve=True))
    output = Path(output)
    state_path = output.parent / "acquisition-state.pt"
    sampler = BalancedAcquisition(datasets, settings.bc.batch_size, steps, seed)
    loader = DataLoader(ConcatDataset(datasets), batch_sampler=sampler, num_workers=settings.bc.workers)
    torch.manual_seed(seed)
    actor = ChunkActor(**model, encoder_weights=ResNet18_Weights.IMAGENET1K_V1 if model["imagenet_normalize"] else None).to(device)
    codec = ActionCodec(targets, model).to(device)
    head = [p for k,p in actor.named_parameters() if not k.startswith("encoder.")]
    lr = settings.bc.learning_rate
    optimizer = torch.optim.AdamW([{"params": actor.encoder.parameters(), "lr": lr*settings.bc.encoder_lr_ratio},
                                   {"params": head}], lr=lr, weight_decay=1e-4)
    history = []
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["spec_hash"] != digest(spec):
            raise ValueError("Acquisition settings changed on resume")
        actor.load_state_dict(saved["actor"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for i in range(len(history)+1, epochs+1):
        torch.manual_seed(seed+i)
        np.random.seed(seed+i)
        sampler.epoch = i
        row = epoch(actor, loader, device, torch.nn.ModuleDict(), codec, settings, targets, optimizer)
        history.append(dict(epoch=i, **row))
        print(f"Shared acquisition {i}/{epochs} · {row}", flush=True)
        save_checkpoint(state_path, dict(spec_hash=digest(spec), history=history,
                                         actor=actor.state_dict(), optimizer=optimizer.state_dict()))
    write_json(output.with_suffix(".json"), dict(spec=spec, history=history))
    save_checkpoint(output, dict(spec=spec, epoch=epochs, actor=actor.state_dict()))
