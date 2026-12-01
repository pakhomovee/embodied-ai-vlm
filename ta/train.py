"""Train deterministic matched chronological episodes. Atomic update-boundary resume."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .core import MODEL, REV, Stream
from .model import Policy
from .prepare import select, sha, write


class Episode:
    def __init__(self, root, row):
        ep = root / row["id"]
        self.frames = np.load(ep / "rgb.npy", mmap_mode="r")
        with np.load(ep / "actions.npz") as f:
            self.actions = f["action"]
        self.candidates = {}
        for r in json.loads((ep / "clips.json").read_text()):
            for t in (
                range(r["span"], r["anchor"] - len(r["targets"]) + 2)
                if r["targets"]
                else ()
            ):
                self.candidates.setdefault(t, []).append(r)
        self.goal = row["goal"]

    def target(self, s):
        origin = s.t - len(s.prefix)
        r = select(self.candidates.get(origin, []), origin)
        k = len(s.prefix)
        return r["targets"][k] if r and k < len(r["targets"]) else None

    def view(self, s):
        return [self.frames[i] for i in s.view()["frames"] if i is not None]


def load_weights(net, ck):
    dest = net.trainables()
    assert dest.keys() == ck["weights"].keys()
    with torch.no_grad():
        for k, v in dest.items():
            v.copy_(ck["weights"][k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--sampler", choices=["sequential", "interleaved"], default="sequential"
    )
    p.add_argument("--memory", choices=[0, 32, 64], type=int, default=0)
    p.add_argument("--arm", choices=list("ABC"), required=True)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mix-after", type=int, default=100)
    p.add_argument(
        "--rollin", choices=["segment", "alternate-token"], default="segment"
    )
    p.add_argument("--source", default=MODEL)
    p.add_argument("--tiny", action="store_true")
    p.add_argument(
        "--overfit",
        type=int,
        default=0,
        help="Repeat the first N physical transitions of one train episode",
    )
    p.add_argument("--init", type=Path, help="Start adaptation from a previous stage")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    assert a.batch > 0 and a.updates > 0
    invocation = perf_counter()
    torch.manual_seed(a.seed)
    device = "cpu" if a.tiny else "cuda"
    net = Policy(a.arm, a.tiny, a.source, memory=a.memory).to(device).eval()
    params = list(net.trainables().values())
    opt = torch.optim.AdamW(params, lr=3e-4)
    episodes = [
        r
        for r in json.loads((a.data / "episodes.json").read_text())
        if r["split"] == "train"
    ]
    for row in episodes:
        for name, expected in row.get("files", {}).items():
            if sha(a.data / row["id"] / name) != expected:
                raise ValueError(f"Changed prepared file {row['id']}/{name}")
    random.Random(1234).shuffle(episodes)
    if a.overfit:
        episodes = episodes[:1]
        episodes[0]["n"] = min(a.overfit, episodes[0]["n"])
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "state.pt"
    config = dict(
        arm=a.arm,
        seed=a.seed,
        tiny=a.tiny,
        source=a.source,
        rev=REV,
        batch=a.batch,
        sampler=a.sampler,
        memory=a.memory,
        rollin=a.rollin,
        mix_after=a.mix_after,
        data=sha(a.data / "episodes.json"),
        overfit=a.overfit,
        init=sha(a.init) if a.init else None,
    )
    if path.exists() and not a.resume:
        raise ValueError("Use --resume or choose a fresh output directory")
    stream = Stream()
    idx = step = 0
    streams = {}
    order = []
    if a.sampler == "interleaved":
        # Alternate whole chronological chunks across independent episodes, visiting
        # every physical transition once per epoch. Store each unfinished thought.
        for offset in range(0, max(r["n"] for r in episodes), a.batch):
            for i, r in enumerate(episodes):
                order.extend(
                    (i, t) for t in range(offset, min(offset + a.batch, r["n"]))
                )
    elapsed = 0.0
    if a.resume or a.init:
        ck = torch.load(
            path if a.resume else a.init, map_location="cpu", weights_only=True
        )
        assert all(
            ck["config"][k] == config[k]
            for k in ("arm", "tiny", "source", "rev", "seed")
        )
        load_weights(net, ck)
        if a.resume:
            previous = dict(ck["config"])
            previous.setdefault("rollin", "alternate-token")
            previous.setdefault("memory", 0)
            previous.setdefault("sampler", "sequential")
            assert config == previous
            opt.load_state_dict(ck["optimizer"])
            stream, idx, step = Stream(**ck["stream"]), ck["idx"], ck["step"]
            streams = {
                i: Stream(**values) for i, values in ck.get("streams", {}).items()
            }
            elapsed = ck["seconds"]
            log = a.out / "updates.jsonl"
            if log.exists():
                lines = [
                    line
                    for line in log.read_text().splitlines()
                    if json.loads(line)["step"] <= step
                ]
                log.write_text("\n".join(lines) + "\n")
    write(
        a.out / "manifest.json",
        dict(
            config=config,
            trainable={k: list(v.shape) for k, v in net.trainables().items()},
            parameters=sum(v.numel() for v in params),
            device=str(torch.cuda.get_device_name() if device == "cuda" else "CPU"),
        ),
    )
    ep = Episode(a.data, episodes[idx])
    initial_step = step
    start = last = perf_counter()
    while step < a.updates:
        opt.zero_grad(set_to_none=True)
        caption_grads = {}
        labels = correct = generated = 0
        sampled = hashlib.sha256()
        asum = tsum = 0.0
        for j in range(a.batch):
            if order:
                chosen, expected = order[(step * a.batch + j) % len(order)]
                if chosen != idx:
                    idx = chosen
                    ep = Episode(a.data, episodes[idx])
                stream = streams.setdefault(idx, Stream())
                assert stream.t == expected
            t = stream.t
            target = ep.target(stream) if a.arm == "C" else None
            if a.rollin == "alternate-token":
                teacher = step < a.mix_after or (step * a.batch + j) % 2 == 0
            else:
                origin = t - len(stream.prefix)
                key = f"{episodes[idx]['id']}:{origin}"
                teacher = (
                    step < a.mix_after or hashlib.sha256(key.encode()).digest()[0] < 128
                )
            sampled.update(f"{episodes[idx]['id']}:{t}:{int(ep.actions[t])}\n".encode())
            _, out, z, logits, _ = net.cycle(
                ep.view(stream), stream, ep.goal, target, teacher
            )
            action = int(ep.actions[t])
            generated += int(z is not None and not (teacher and target is not None))
            al = F.cross_entropy(out, out.new_tensor([action], dtype=torch.long))
            if target is not None:
                tl = F.cross_entropy(
                    logits, logits.new_tensor([target], dtype=torch.long)
                )
                # Separate denominators, even when generated EOS changes the labeled count.
                grads = torch.autograd.grad(
                    tl, params, allow_unused=True, retain_graph=True
                )
                for i, g in enumerate(grads):
                    if g is not None:
                        if i in caption_grads:
                            caption_grads[i].add_(g)
                        else:
                            caption_grads[i] = g
                labels += 1
                tsum += tl.item()
            (al / a.batch).backward()
            asum += al.item()
            correct += int(out.argmax() == action)
            stream.advance(z, action, net.tok.eos_token_id)
            if stream.t == episodes[idx]["n"]:
                stream = Stream()
                if order:
                    streams.pop(idx)
                else:
                    idx = (idx + 1) % len(episodes)
                    ep = Episode(a.data, episodes[idx])
        if step == 0:
            norms = {
                k: v.grad.norm().item()
                for k, v in net.trainables().items()
                if v.grad is not None
            }
            assert max(v for k, v in norms.items() if "expert.visual" in k) > 0
            if a.arm != "A":
                assert max(v for k, v in norms.items() if ".up.weight" in k) > 1e-10
                assert max(v for k, v in norms.items() if "expert.text" in k) > 0
            if a.memory:
                for part in ("memory.projection", "memory.resample", "gate"):
                    assert max(v for k, v in norms.items() if part in k) > 1e-10
            write(a.out / "action-only-gradients.json", norms)
        for i, g in caption_grads.items():
            if params[i].grad is None:
                params[i].grad = g / labels
            else:
                params[i].grad.add_(g, alpha=1 / labels)
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        step += 1
        sec = elapsed + perf_counter() - start
        with (a.out / "updates.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        step=step,
                        actions=step * a.batch,
                        acc=correct / a.batch,
                        action_ce=asum / a.batch,
                        labels=labels,
                        generated=generated,
                        sample_sha=sampled.hexdigest(),
                        text_ce=tsum / labels if labels else None,
                        seconds=sec,
                        updates_s=step / sec,
                        peak_bytes=torch.cuda.max_memory_allocated()
                        if device == "cuda"
                        else None,
                    )
                ),
                file=f,
            )
        if step == 1 or step == a.updates or perf_counter() - last >= 600:
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    weights={k: v.detach().cpu() for k, v in net.trainables().items()},
                    optimizer=opt.state_dict(),
                    config=config,
                    stream=vars(stream),
                    streams={i: vars(v) for i, v in streams.items()},
                    idx=idx,
                    step=step,
                    seconds=sec,
                ),
                tmp,
            )
            tmp.replace(path)
            last = perf_counter()

    with (a.out / "ledger.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    device=device,
                    device_name=torch.cuda.get_device_name()
                    if device == "cuda"
                    else "CPU",
                    hours=(perf_counter() - invocation) / 3600,
                    load_seconds=start - invocation,
                    start_update=initial_step,
                    end_update=step,
                    sampled_actions=(step - initial_step) * a.batch,
                )
            ),
            file=f,
        )


if __name__ == "__main__":
    main()
