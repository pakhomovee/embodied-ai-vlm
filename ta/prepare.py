"""Prepare indexed episodes from verified public files or the existing local teacher shards."""

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from transformers import AutoTokenizer

from .core import DOJO, MODEL, REV

ROOT = Path(".runtime/ta")
MULTI = ["Move Towards", "Stay", "Approach", "Flee", "Explore"]
STAGES = [
    "collect wood",
    "place table",
    "craft wood pickaxe",
    "mine stone",
    "return to table",
    "craft stone pickaxe",
]


def write(path, value):
    path.write_text(json.dumps(value, indent=1) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(row):
    dest = ROOT / row["name"]
    if dest.exists() and sha(dest) == row["sha256"]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urlopen(row["contentUrl"], timeout=180) as src, tmp.open("wb") as out:
        shutil.copyfileobj(src, out)
    assert sha(tmp) == row["sha256"], dest
    tmp.replace(dest)
    return dest


def resources(mode, upstream):
    assert (
        subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
        ).strip()
        == DOJO
    )
    manifests = upstream / "docs/dataset/croissant"
    if mode == "sample":
        for row in json.loads((manifests / "CrafterDojo-sample.json").read_text())[
            "distribution"
        ]:
            fetch(row)
        return ROOT / "raw"
    import zstandard

    dest = ROOT / "selected-raw"
    for policy in ("Gatherer", "Survival"):
        row = json.loads((manifests / f"CrafterPlay-{policy}.json").read_text())[
            "distribution"
        ][0]
        path = fetch(row)
        with (
            path.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as stream,
            tarfile.open(fileobj=stream, mode="r|") as tar,
        ):
            for member in tar:
                name = Path(member.name)
                if not member.isfile() or name.suffix not in (
                    ".pkl",
                    ".txt",
                    ".mp4",
                    ".npz",
                ):
                    continue
                number = name.stem.rsplit("_", 1)[-1]
                if not number.isdigit() or not 5 <= int(number) < 45:
                    continue
                out = (
                    dest
                    / f"{policy.lower()}-10B"
                    / "Craftax-Classic-Symbolic-v1"
                    / name.parent.name
                    / name.name
                )
                out.parent.mkdir(exist_ok=True, parents=True)
                with out.open("wb") as handle:
                    shutil.copyfileobj(tar.extractfile(member), handle)
    return dest


def clips(captions, actions, n, tok):
    rows = []
    for (start, end), text, rule in captions:
        start, end = int(start), int(end)
        anchor = end - 2
        assert end - start == 6 and start >= 0 and anchor < len(actions)
        if anchor >= n:
            continue
        ids = tok.encode(text, add_special_tokens=False)
        span = start if rule in MULTI else anchor
        if rule == "Move Towards":
            direction = dict(north=3, south=4, east=2, west=1)[text.split()[-1]]
            assert np.all(actions[start : anchor + 1] == direction)
        if rule == "Craft":
            assert actions[anchor] in range(11, 17)
        if rule == "Construct":
            assert actions[anchor] in range(7, 11)
        event = rule in (
            "Craft",
            "Construct",
            "Harvest",
            "Kill",
            "Block Attack",
        ) and not (rule == "Harvest" and "sapling" in text)
        prospective = (rule in MULTI and len(ids) + 1 <= anchor - span + 1) or event
        rows.append(
            dict(
                start=start,
                end=end,
                anchor=anchor,
                raw=text,
                rule=rule,
                span=span,
                ids=ids,
                targets=(ids + [tok.eos_token_id] if rule in MULTI else ids[:1])
                if prospective
                else [],
            )
        )
    return rows


def select(rows, t):
    valid = [
        r
        for r in rows
        if r["targets"] and r["span"] <= t and t + len(r["targets"]) - 1 <= r["anchor"]
    ]
    return min(
        valid,
        key=lambda r: (r["rule"] == "Explore", r["anchor"], r["raw"]),
        default=None,
    )


def public(raw, out, tok, limit):
    import imageio.v2 as im

    episodes = []
    for src in sorted(raw.rglob("action_*.pkl")):
        base = src.parents[1]
        policy = base.parent.name
        num = src.stem.split("_")[-1]
        key = f"{policy}-{num}"
        ids, null, sleep = pickle.loads(src.read_bytes())
        T = int((base / "len" / f"len_{num}.txt").read_text())
        ids = np.asarray(ids).reshape(T)
        assert len(null) == len(sleep) == T and np.all((0 <= ids) & (ids < 17))
        n = min(limit, T)
        with np.load(base / "state" / f"episode_{num}.npz") as states:
            np.testing.assert_array_equal(states["action"].reshape(T), ids)
            assert len(states["timestep"]) == T + 1
            world = hashlib.sha256(states["map"][0].tobytes()).hexdigest()
        ep = out / key
        ep.mkdir(exist_ok=True)
        with im.get_reader(
            base / "video" / f"video_{num}.mp4", format="ffmpeg"
        ) as reader:
            assert reader.count_frames() == T + 1
            for i, frame in enumerate(reader):
                if i == 0:
                    frames = np.lib.format.open_memmap(
                        ep / "rgb.npy",
                        mode="w+",
                        dtype="uint8",
                        shape=(n + 1, *frame.shape),
                    )
                frames[i] = frame
                if i == n:
                    break
            assert i == n
            del frames
        caption = base / "caption" / f"episode_{num}.pkl"
        annotations = clips(pickle.loads(caption.read_bytes()), ids, n, tok)
        write(ep / "clips.json", annotations)
        np.savez(ep / "actions.npz", action=ids[:n], null=null[:n], sleep=sleep[:n])
        episodes.append(
            dict(
                id=key,
                group=num,
                world=world,
                n=n,
                goal=int(policy.startswith("gatherer")),
                caption_sha=sha(caption),
                actions_sha=sha(src),
                source=str(base),
                original_actions=T,
            )
        )
    # Conservatively group matching numeric IDs across experts, also equal initial maps.
    groups = {r["group"]: {r["group"]} for r in episodes}
    worlds = {}
    for r in episodes:
        g = r["group"]
        other = worlds.setdefault(r["world"], g)
        merged = groups[g] | groups[other]
        for member in merged:
            groups[member] = merged
    ordered = sorted(
        {min(v) for v in groups.values()},
        key=lambda k: hashlib.sha256(k.encode()).digest(),
    )
    for r in episodes:
        i = ordered.index(min(groups[r["group"]]))
        r["split"] = ("val", "test")[i % 10] if i % 10 < 2 else "train"
    return episodes


def local_labels(stages, tok, route_actions=None):
    labels = []
    words = [STAGES[stage] for stage in stages]
    if route_actions is not None:
        from .core import ACTIONS

        words = [
            ("move " + ACTIONS[a].lower()) if stage == 0 and 1 <= a <= 4 else word
            for a, stage, word in zip(route_actions, stages, words)
        ]
    end = len(stages) - 1
    for t in reversed(range(len(stages))):
        if t + 1 < len(words) and words[t] != words[t + 1]:
            end = t
        ids = tok.encode(words[t], add_special_tokens=False)
        targets = (
            ids + [tok.eos_token_id]
            if end - t >= len(ids)
            else ids[:1]
            if t == end
            else []
        )
        labels.append(
            dict(
                span=t,
                anchor=end,
                raw=words[t],
                ids=ids,
                rule="local teacher stage",
                targets=targets,
            )
        )
    return list(reversed(labels))


from functools import lru_cache


@lru_cache(maxsize=1)
def local_renderers():
    import jax
    from craftax.craftax_classic.renderer import make_craftax_pixel_renderer

    from checkpoint.night.settings import envs

    env, _ = envs()
    return env, jax.jit(make_craftax_pixel_renderer(16)), jax.jit(env.get_obs)


def high_local(rows, seed, paired):
    import jax

    from checkpoint.tasks import image_of

    env, high, native = local_renderers()
    rng, reset = jax.random.split(jax.random.key(seed))
    obs, state = env.reset(reset, env.default_params)
    if paired:
        state = state.replace(inventory=state.inventory.replace(wood=np.int32(3)))
        obs = native(state)
    frames = []
    for _, native, action, _ in rows:
        np.testing.assert_array_equal(native, np.array(image_of(obs)))
        frames.append(np.array(image_of(high(state) / 255)))
        rng, key = jax.random.split(rng)
        obs, state, *_ = env.step(key, state, action, env.default_params)
    return frames


def routes(out, tok, render):

    from checkpoint.night.settings import (
        BASE,
        generate,
        params_for,
        transition_key,
    )
    from checkpoint.tasks import FLAGS, decide, image_of

    env, high, native = local_renderers()
    episodes = []
    for seed in range(BASE["S2"] + 2000, BASE["S2"] + 2020):
        for variant in ("clear", "barrier"):
            key = f"route-S2-{seed}-{variant}"
            state, _ = generate(env, dict(seed=seed, family="S2", variant=variant))
            frames = []
            actions = []
            stages = []
            for t in range(128):
                obs = high(state) / 255 if render == "16px" else native(state)
                frames.append(np.array(image_of(obs)))
                stage, act = decide(state, 0)
                stages.append(stage)
                actions.append(act.value)
                _, state, _, done, _ = env.step(
                    transition_key(seed, t), state, act.value, params_for(env, "S2")
                )
                if state.achievements[FLAGS[2].value] or done:
                    break
            assert state.achievements[FLAGS[2].value]
            ep = out / key
            ep.mkdir(exist_ok=True)
            np.save(ep / "rgb.npy", np.stack(frames))
            np.savez(ep / "actions.npz", action=np.array(actions))
            write(ep / "clips.json", local_labels(stages, tok, actions))
            episodes.append(
                dict(
                    id=key,
                    n=len(stages),
                    goal=2,
                    group=seed,
                    split="train",
                    render=render,
                )
            )
    return episodes


def local(out, tok, render):
    episodes = []
    for split in ("train", "dev"):
        records = defaultdict(list)
        for path in sorted(Path("checkpoint/data", split).glob("*.npz")):
            with np.load(path) as shard:
                arrays = {k: shard[k] for k in shard.files}
            for i, frame in enumerate(arrays["rgb"]):
                key = tuple(int(arrays[k][i]) for k in ("seed", "task", "paired"))
                records[key].append(
                    (
                        int(arrays["tick"][i]),
                        frame,
                        int(arrays["action"][i]),
                        int(arrays["label_stage"][i]),
                    )
                )
        for (seed, task, paired), rows in records.items():
            assert [r[0] for r in rows] == list(range(len(rows)))
            key = f"local-{seed}-{task}-{paired}"
            ep = out / key
            ep.mkdir(exist_ok=True)
            np.save(
                ep / "rgb.npy",
                np.stack(
                    [r[1] for r in rows]
                    if render == "native"
                    else high_local(rows, seed, paired)
                ),
            )
            np.savez(ep / "actions.npz", action=[r[2] for r in rows])
            write(ep / "clips.json", local_labels([r[3] for r in rows], tok))
            episodes.append(
                dict(
                    id=key,
                    n=len(rows),
                    goal=2 + task,
                    group=seed,
                    render=render,
                    split="train" if split == "train" else "val",
                )
            )
    return episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["local", "local-route", "sample", "selected"])
    p.add_argument("--tokenizer", default=MODEL)
    p.add_argument("--upstream", type=Path, default=Path(".runtime/dojo"))
    p.add_argument("--render", choices=["native", "16px"], default="native")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=REV, use_fast=False)
    out = ROOT / (a.mode + ("-16px" if a.render == "16px" else ""))
    out.mkdir(parents=True, exist_ok=True)
    episodes = (
        local(out, tok, a.render)
        if a.mode.startswith("local")
        else public(
            resources(a.mode, a.upstream),
            out,
            tok,
            900 if a.mode == "selected" else 10000,
        )
    )
    if a.mode == "local-route":
        episodes.extend(routes(out, tok, a.render))
    assert episodes
    for r in episodes:
        ep = out / r["id"]
        r["files"] = {
            name: sha(ep / name) for name in ("actions.npz", "clips.json", "rgb.npy")
        }
    write(
        out / "source.json",
        dict(
            mode=a.mode,
            tokenizer=MODEL,
            revision=REV,
            dojo_revision=DOJO,
            versions={"KS1IAJ": "1.1", "JXNHRB": "1.0", "FHR2KS": "1.0"},
            render=a.render if a.mode.startswith("local") else "published 144x144",
            selection="published IDs 5..44, up to 900 pre-action transitions"
            if a.mode == "selected"
            else a.mode,
        ),
    )
    write(out / "episodes.json", episodes)
    print(
        {
            split: sum(r["n"] for r in episodes if r["split"] == split)
            for split in ("train", "val", "test")
        }
    )


if __name__ == "__main__":
    main()
