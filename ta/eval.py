"""Greedy TA rollout and fixed-context before/after-token diagnostics."""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .core import ACTIONS, GOALS, PLANS, Stream
from .model import Policy
from .prepare import sha, write
from .train import Episode, load_weights


def restore(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["config"]
    torch.manual_seed(c["seed"])
    net = (
        Policy(c["arm"], c["tiny"], c["source"], memory=c.get("memory", 0))
        .to("cpu" if c["tiny"] else "cuda")
        .eval()
    )
    load_weights(net, ck)
    return net


def decision(net, frames, s, goal, teacher, pre, plan, forced=None):
    a, b, z, _, times = net.cycle(frames, s, goal, forced, forced is not None, plan)
    action = int((a if pre else b).argmax())
    row = dict(
        **s.view(),
        token=z,
        text=net.tok.decode([z]) if z is not None else "",
        teacher=teacher,
        logits_pre=a[0].tolist(),
        logits_post=b[0].tolist(),
        probabilities_pre=a[0].softmax(0).tolist(),
        probabilities_post=b[0].softmax(0).tolist(),
        correct_pre=int(a.argmax()) == teacher,
        correct_post=int(b.argmax()) == teacher,
        action=action,
        timing=times,
    )
    return row


def offline(net, a):
    rows = [
        r
        for r in json.loads((a.data / "episodes.json").read_text())
        if r["split"] == a.split
    ][: a.limit]
    assert rows
    for r in rows:
        s = Stream()
        ep = Episode(a.data, r)
        events = []
        for t, action in enumerate(ep.actions):
            frames = ep.view(s)
            e = decision(net, frames, s, ep.goal, int(action), False, PLANS[ep.goal])
            e["boundary"] = s.advance(e["token"], int(action), net.tok.eos_token_id)
            events.append(e)
        write(
            a.out / (r["id"] + ".json"),
            dict(id=r["id"], seed=r["group"], events=events, mode="recorded actions"),
        )


def generated_plan(net, frame, goal):
    v = net.see(frame, dict(lookup=0.0, preprocess=0.0, encode=0.0))
    if net.memory:
        net.memory.set_frames(v[None])
    ctx = torch.cat(
        [
            net.embed(net.encode("<|im_start|>user\n<img>")),
            v,
            net.embed(
                net.encode(
                    f"</img>\nGive a short plan to {GOALS[goal]}.<|im_end|>\n<|im_start|>assistant\n"
                )
            ),
        ]
    )[None]
    ids = []
    for _ in range(32):
        h = net.lm.model(inputs_embeds=ctx, use_cache=False).last_hidden_state
        z = int(net.lm.lm_head(h[:, -1]).argmax())
        if z == net.tok.eos_token_id:
            break
        ids.append(z)
        ctx = torch.cat([ctx, net.embed([z])[None]], dim=1)
    return net.tok.decode(ids)


def live(net, a):
    import jax
    from flax import serialization

    from checkpoint.night.settings import (
        BASE,
        ROOT,
        VARIANTS,
        envs,
        generate,
        params_for,
        transition_key,
    )
    from checkpoint.tasks import FLAGS, Action, decide, image_of

    assert ACTIONS == [x.name for x in Action]
    env, _ = envs()
    _, template = env.reset(jax.random.PRNGKey(0), env.default_params)
    from craftax.craftax_classic.renderer import make_craftax_pixel_renderer

    high = jax.jit(make_craftax_pixel_renderer(16))
    render = jax.jit(env.get_obs)
    cases = json.loads((ROOT / "cases.json").read_text())
    fresh = a.split == "confirm"
    if fresh:
        cases = [
            dict(id=f"{a.family}-{seed}-{v}", family=a.family, seed=seed, variant=v)
            for seed in range(
                BASE[a.family] + 1000,
                BASE[a.family] + 1000 + (50 if a.family == "S0" else 20),
            )
            for v in VARIANTS[a.family]
        ]
    else:
        cases = [
            c
            for c in cases
            if c["family"] == a.family and c["split"] == "dev" and c["eligible"]
        ]
    seeds = sorted({c["seed"] for c in cases})[: a.limit]
    # Warm shape-specific simulator and model kernels on a disposable reset.
    warm_start = net.stamp()
    warm_obs, warm_state = env.reset(jax.random.PRNGKey(113), env.default_params)
    warm_stream = Stream()
    warm_frames = deque(maxlen=3)
    for t in range(3):
        warm_frames.append(
            np.array(
                image_of(high(warm_state) / 255 if a.render == "16px" else warm_obs)
            )
        )
        _, _, z, _, _ = net.cycle(list(warm_frames), warm_stream, 2)
        warm_stream.advance(z, 0, net.tok.eos_token_id)
        warm_obs, warm_state, *_ = env.step(
            transition_key(113, t), warm_state, 0, params_for(env, a.family)
        )
        jax.block_until_ready(warm_obs)
    with (a.out / "warmup.jsonl").open("a") as f:
        print(json.dumps(dict(seconds=net.stamp() - warm_start, seed=113)), file=f)
    for c in cases:
        if c["seed"] not in seeds:
            continue
        dest = a.out / (c["id"] + ".json")
        if dest.exists():
            continue
        seed = c["seed"]
        task = int(a.family == "S4")
        params = params_for(env, a.family)
        if fresh:
            state, meta = generate(env, c)
            blob = serialization.to_bytes(state)
            route = []
            if a.family in ("S1", "S2", "S3"):
                ref = state
                for t in range(128):
                    _, teacher = decide(ref, task)
                    route.append(teacher.name)
                    _, ref, _, done, _ = env.step(
                        transition_key(seed, t), ref, teacher.value, params
                    )
                    if ref.achievements[FLAGS[2].value] or done:
                        break
                if not ref.achievements[FLAGS[2].value]:
                    write(
                        dest,
                        dict(
                            id=c["id"],
                            seed=seed,
                            eligible=False,
                            reason="teacher missed",
                            teacher=route,
                        ),
                    )
                    continue
        else:
            blob = (ROOT / "states" / (c["id"] + ".msgpack")).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == c["state_sha"]
            state = serialization.from_bytes(template, blob)
            meta = c["meta"]
            route = c.get("teacher", [])
        start = perf_counter()
        obs = render(state)
        s = Stream()
        events = []
        frames = deque(maxlen=3)
        first = {}
        net.cache.clear()
        plan = PLANS[2 + task]
        if a.plan == "generated":
            plan = generated_plan(
                net,
                np.array(image_of(high(state) / 255 if a.render == "16px" else obs)),
                2 + task,
            )
        startup = net.stamp() - start
        last = net.stamp()
        origin = np.asarray(state.player_position)
        axis = np.asarray(meta["forward"]) - origin if "forward" in meta else None
        seen = None
        entered = retreated = recovered = False
        for t in range(a.cap or (256 if task else 128)):
            begin = net.stamp()
            frame = np.array(image_of(high(state) / 255 if a.render == "16px" else obs))
            frames.append(frame)
            prepared = net.stamp() - begin
            stage, teacher = decide(state, task)
            pos = np.asarray(state.player_position)
            if axis is not None:
                if seen is None and np.all(
                    np.abs(np.asarray(meta["wall"]) - pos) <= [3, 4]
                ):
                    seen = t
                along = int((pos - origin) @ axis)
                entered |= along >= 1 and np.all(pos - origin == along * axis)
                retreated |= entered and seen is not None and along <= 0
            e = decision(net, list(frames), s, 2 + task, teacher.value, a.pre, plan)
            dispatch = net.stamp()
            action = e["action"]
            e.update(
                frame_sha=hashlib.sha256(frame.tobytes()).hexdigest(),
                stage=stage,
                interval=dispatch - last,
                pos=pos.tolist(),
                thought=net.tok.decode(
                    s.prefix + ([e["token"]] if e["token"] is not None else [])
                ),
            )
            before = state
            obs, state, reward, done, _ = env.step(
                transition_key(seed, t), state, action, params
            )
            jax.block_until_ready(obs)
            e["timing"].update(game=net.stamp() - dispatch, observation=prepared)
            e["boundary"] = s.advance(e["token"], action, net.tok.eos_token_id)
            assert s.t == t + 1 and int(state.timestep) == int(before.timestep) + 1
            inventory_changed = any(
                int(x) != int(y)
                for x, y in zip(
                    jax.tree.leaves(state.inventory), jax.tree.leaves(before.inventory)
                )
            )
            blocked = (
                action in (1, 2, 3, 4)
                and np.array_equal(pos, state.player_position)
                and int(state.player_direction) == int(before.player_direction)
            )
            ineffective = (
                action == 5
                and not inventory_changed
                and not reward
                and np.array_equal(before.map, state.map)
                and int(before.player_drink) == int(state.player_drink)
            )
            e.update(
                blocked=bool(blocked),
                ineffective_do=bool(ineffective),
                inventory_changed=inventory_changed,
                wood_after=int(state.inventory.wood),
                pos_after=np.asarray(state.player_position).tolist(),
            )
            events.append(e)
            for flag in FLAGS:
                if state.achievements[flag.value]:
                    first.setdefault(flag.name, t + 1)
            recovered |= retreated and FLAGS[0].name in first
            success = FLAGS[4 if task else 2].name in first
            if success or done:
                break
            last = dispatch
        tmp = dest.with_suffix(".tmp")
        write(
            tmp,
            dict(
                id=c["id"],
                seed=seed,
                eligible=True,
                variant=c["variant"],
                reset_sha=hashlib.sha256(blob).hexdigest(),
                teacher_route=route,
                first=first,
                success=success,
                death=bool(done and state.player_health <= 0),
                timeout=not (success or done),
                wall_seen=seen,
                entered=bool(entered),
                retreated=bool(retreated),
                recovered=bool(recovered),
                plan=plan,
                startup=startup,
                seconds=net.stamp() - start,
                events=events,
            ),
        )
        tmp.replace(dest)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["offline", "live"])
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "confirm", "val", "test"], default="dev")
    p.add_argument("--data", type=Path)
    p.add_argument("--family", choices=["S0", "S1", "S2", "S3", "S4"], default="S0")
    p.add_argument("--render", choices=["native", "16px"], default="native")
    p.add_argument("--pre", action="store_true")
    p.add_argument("--plan", choices=["recipe", "generated"], default="recipe")
    p.add_argument("--limit", type=int, default=100000)
    p.add_argument("--cap", type=int)
    a = p.parse_args()
    assert (a.split in ("val", "test")) == (a.mode == "offline")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        weights=sha(a.state),
        **{k: str(v) for k, v in vars(a).items() if k not in ("out", "limit")},
    )
    manifest["fit"] = json.loads((a.state.parent / "manifest.json").read_text())
    path = a.out / "run.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    write(path, manifest)
    start = perf_counter()
    net = restore(a.state)
    loaded = net.stamp()
    if a.pre:
        assert net.arm == "C"
    if a.mode == "live":
        live(net, a)
    else:
        offline(net, a)
    with (a.out / "ledger.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    device=str(net.expert.query.device),
                    device_name="CPU" if net.tiny else torch.cuda.get_device_name(),
                    hours=(net.stamp() - start) / 3600,
                    load_seconds=loaded - start,
                )
            ),
            file=f,
        )


if __name__ == "__main__":
    main()
