"""Teacher-forced chunk diagnostics on deterministic, unaugmented episode windows."""
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def physical_errors(predicted, actions, mask, joints, targets):
    """Reconstruct issued predictions by sequentially applying the same bounds as JointTargets."""
    span = torch.as_tensor(targets.span, device=actions.device)
    slew = torch.as_tensor(targets.slew, device=actions.device)
    lower = torch.as_tensor(targets.lower, device=actions.device)

    def physical(x):
        return lower + span * (x + 1) / 2

    raw, truth = physical(predicted), physical(actions)
    prev = physical(joints[:, -1])
    issued = []
    for proposal in raw.unbind(1):
        prev = proposal.clamp(prev - slew, prev + slew).clamp(lower, lower + span)
        issued.append(prev)
    limited = torch.stack(issued, 1)
    anchor = physical(joints[:, -1:])
    moving = (truth - anchor).abs() > 1
    right = (truth - anchor) * (limited - anchor) > 0
    return {"raw": (raw - truth).abs(), "limited": (limited - truth).abs(),
            "copy": (anchor - truth).abs(), "measured": (physical(joints[:, 1:2]) - truth).abs(),
            "clip": (raw - limited).abs().amax(-1) > 1e-5, "clip_amount": (raw - limited).abs(),
            "moving": moving, "correct": right & moving, "valid": mask}


def summarize(data, indices, horizon):
    valid = data["valid"][indices, :horizon]
    row = {"starts": len(indices), "steps": int(valid.sum())}
    for key in ("raw", "limited", "copy", "measured", "clip_amount"):
        error = data[key][indices, :horizon][valid]
        row[key + "_mae"] = error.mean(0).tolist()
    row["clip_rate"] = float(data["clip"][indices, :horizon][valid].mean())
    moving = int(data["moving"][indices, :horizon][valid].sum())
    row["direction_accuracy"] = (float(data["correct"][indices, :horizon][valid].sum() / moving)
                                 if moving else None)
    return row


def windows(dataset, stride, attempts=None):
    groups = defaultdict(list)
    starts = []
    for index, (i, t) in enumerate(dataset.index):
        demo = dataset.demos[i]
        if (t - demo.metadata.get("expert_start", 0)) % stride:
            continue
        phase = demo.metadata.get("phases")
        source = demo.metadata.get("recovery", {}).get("kind", demo.metadata.get("criterion", "original"))
        groups["phase/" + (phase[t] if phase else "unknown")].append(len(starts))
        groups["source/" + source].append(len(starts))
        if attempts is not None:
            labels = attempts[i]
            groups["attempt/clean" if labels.clean else "attempt/retry"].append(len(starts))
            if labels.phases[t] == "closure":
                groups["attempt/successful_closure"].append(len(starts))
            if labels.roles[t] == "failed":
                groups["attempt/failed"].append(len(starts))
            if labels.roles[t] == "realign":
                groups["attempt/realignment"].append(len(starts))
            if labels.recovery[t]:
                groups["attempt/recovery"].append(len(starts))
        starts.append(index)
    groups["all"] = list(range(len(starts)))
    return starts, groups


@torch.inference_mode()
def diagnose(actor, codec, dataset, device, batch_size, stride=5, attempts=None):
    if dataset.augment:
        raise ValueError("Offline metrics require unaugmented windows")
    actor.eval()
    starts, groups = windows(dataset, stride, attempts)
    values = defaultdict(list)
    # Keep one representative input per phase per episode for matched cross-episode swaps.
    probes = defaultdict(dict)
    for name, ids in groups.items():
        if name.startswith("phase/"):
            by_episode = defaultdict(list)
            for i in ids:
                by_episode[dataset.index[starts[i]][0]].append(i)
            for ep, rows in by_episode.items():
                probes[rows[len(rows)//2]][name] = ep
    samples = defaultdict(list)
    pos = 0
    for inputs, actions, mask, *_ in DataLoader(Subset(dataset, starts), batch_size=batch_size):
        for j in range(len(actions)):
            for name in probes.get(pos + j, {}):
                samples[name].append((inputs["rgb"][j].clone(), inputs["joints"][j].clone(),
                                      actions[j].clone(), mask[j].clone()))
        pos += len(actions)
        x = {key: v.to(device) for key, v in inputs.items()}
        decoded = codec.decode(actor(**x), x["joints"])
        errors = physical_errors(decoded, actions.to(device), mask.to(device), x["joints"], dataset.targets)
        for k, v in errors.items():
            values[k].append(v.cpu().numpy())
    data = {k: np.concatenate(v) for k, v in values.items()}
    horizons = sorted({min(k, dataset.horizon) for k in (1, 5, 15, 30)})
    report = {name: {str(k): summarize(data, ids, k) for k in horizons} for name, ids in groups.items()}
    swaps = {}
    for name, group in samples.items():
        if len(group) < 2:
            continue
        rgb, joints, truth, valid = [torch.stack(v).to(device) for v in zip(*group)]
        scores = {"episodes": len(group)}
        for intervention in ("original", "front", "wrist", "command"):
            x, q = rgb.clone(), joints.clone()
            if intervention == "command":
                q[:, -1] = joints[:, -1].roll(1, 0)
            elif intervention != "original":
                view = int(intervention == "wrist")
                x[:, :, view] = rgb[:, :, view].roll(1, 0)
            # Perturb only the network input. Preserve the real decoding anchor.
            preds = torch.cat([actor(a, b) for a, b in zip(x.split(batch_size), q.split(batch_size))])
            err = (codec.decode(preds, joints) - truth).abs().mean(-1)
            scores[intervention] = float(((err * valid).sum(1) / valid.sum(1)).mean())
        swaps[name] = scores
    return {"stride": stride, "groups": report, "swap_l1": swaps}
