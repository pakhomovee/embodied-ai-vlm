"""Train language-only LoRA and refit a residual action projection on scheduled Craftax prefixes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import torch
from craftax.craftax_env import make_craftax_env_from_name
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .decision_audit import CNN, controller, digest, scores
from .generation_probe import PLAN_PROMPT
from .paired_decision import with_wood
from .planner import MODEL_REVISION, Planner
from .schedule_data import CONFIRM, DATA, PRIMARY, SHORT, STEPS
from .tasks import FLAGS, Action, image_of
from .wood_inputs import read_count

RECIPE = "; ".join(STEPS)
SEEDS = (37, 91)


def emit(path, **row):
    with path.open("a") as stream:
        print(json.dumps(row), file=stream)


def long_prompt(count):
    return PLAN_PROMPT + f" Current inventory: {count} wood."


def short_prompt(count, previous, plan):
    return (
        f"Make a wooden pickaxe. Plan: {plan}. Current inventory: {count} wood. "
        f"Previous action: {Action(previous).name}. Give the next instruction in two words."
    )


class LowRank(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.down = nn.Linear(
            layer.in_features,
            8,
            bias=False,
            device=layer.weight.device,
            dtype=torch.float32,
        )
        self.up = nn.Linear(
            8,
            layer.out_features,
            bias=False,
            device=layer.weight.device,
            dtype=torch.float32,
        )
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (2 * self.up(self.down(x.float()))).to(x.dtype)


class ScheduledPlanner(Planner):
    def __init__(self, sample):
        super().__init__()
        self.eos = self.net.generation_config.eos_token_id
        assert isinstance(self.eos, int)
        # Native frames have the same image-token layout. Verify the reconstructed
        # IDs against the pinned processor before reusing the visual token prefix.
        ids = self.prompt(sample, PLAN_PROMPT)["input_ids"][0].tolist()
        marker = self.processor.fake_image_token_id
        self.visual_ids = ids[: len(ids) - ids[::-1].index(marker)]
        self.prompt_cache = {}
        for text in (PLAN_PROMPT, short_prompt(1, 0, RECIPE)):
            assert (
                self.chat_ids(text)
                == self.prompt(sample, text)["input_ids"][0].tolist()
            )

    def chat_ids(self, text):
        if text not in self.prompt_cache:
            chat = self.processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": text}],
                    }
                ],
                add_generation_prompt=True,
            )
            self.prompt_cache[text] = self.visual_ids + self.tokens(
                chat.split("<image>", 1)[1]
            )
        return self.prompt_cache[text]

    @torch.no_grad()
    def see(self, image):
        assert image.size == (63, 63)
        inputs = self.prompt(image, PLAN_PROMPT)
        return self.net.get_image_features(
            inputs.pixel_values, inputs.pixel_attention_mask
        )

    def hidden(self, visual, text, prefix):
        prompt = self.chat_ids(text)
        ids = torch.tensor([prompt + prefix], device="cuda")
        out = self.net.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            image_hidden_states=visual,
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state[0, len(prompt) - 1 :]

    @torch.no_grad()
    def greedy(self, visual, text, cap):
        ids, vectors, delay = [], [], []
        for _ in range(cap + 1):
            start = perf_counter()
            h = self.hidden(visual, text, ids)[-1]
            token = int(self.net.lm_head(h).argmax())
            vectors.append(h.float().cpu().numpy())
            delay.append(perf_counter() - start)
            if len(ids) == cap or (ids and ids[-1] == self.eos):
                break
            ids.append(token)
        return ids, np.stack(vectors), delay

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def enable_adapter(self):
        for layer in self.net.model.text_model.layers[-12:]:
            for name in ("q_proj", "v_proj"):
                module = getattr(layer.self_attn, name)
                setattr(layer.self_attn, name, LowRank(module))
        return {k: v for k, v in self.net.named_parameters() if v.requires_grad}

    def remove_adapter(self):
        for layer in self.net.model.text_model.layers[-12:]:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, getattr(layer.self_attn, name).base)


def train_language(model, rows, visuals, start_stage, out, seed):
    torch.manual_seed(seed)
    params = model.enable_adapter()
    optimizer = torch.optim.AdamW(params.values(), lr=0.0006)
    rng = np.random.default_rng(seed)
    # Equal stage sampling prevents gathering frames from swamping placement.
    stage_rows = [
        [i for i, r in enumerate(rows) if r["stage"] == stage] for stage in range(3)
    ]
    objectives = [(stage, long) for stage in range(3) for long in (False, True)]
    loss_log = []
    for epoch in range(80):
        for index in rng.permutation(len(objectives)):
            stage, long = objectives[index]
            i = int(rng.choice(stage_rows[stage]))
            r = rows[i]
            if long:
                text = long_prompt(r["count"])
                target = "; ".join(STEPS[stage:])
            else:
                plan = "; ".join(STEPS[start_stage[r["seed"], r["group"]] :])
                text = short_prompt(r["count"], r["previous"], plan)
                target = SHORT[stage]
            ids = model.tokens(" " + target) + [model.eos]
            hs = model.hidden(visuals[i].cuda(), text, ids[:-1])
            logits = model.net.lm_head(hs).float()
            losses = F.cross_entropy(
                logits, torch.tensor(ids, device="cuda"), reduction="none"
            )
            # Supervise completion and give the prefix available at dispatch its own loss.
            loss = (
                losses.mean()
                if long
                else (losses.mean() + losses[: r["budget"]].mean()) / 2
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_log.append(float(loss.detach()))
    torch.save({k: v.detach().cpu() for k, v in params.items()}, out / "lora.pt")
    for v in params.values():
        v.requires_grad_(False)
    emit(
        out / "training.jsonl",
        updates=len(loss_log),
        trainable=sum(v.numel() for v in params.values()),
        first60=np.mean(loss_log[:60]),
        last60=np.mean(loss_log[-60:]),
        seed=seed,
    )


@torch.no_grad()
def action_examples(model, rows, visuals, bases, out):
    h, base, target = [], [], []
    for i, r in enumerate(rows):
        vision = visuals[i].cuda()
        if not r["tick"]:
            plan = model.decode(model.greedy(vision, long_prompt(r["count"]), 32)[0])
        prompt = short_prompt(r["count"], r["previous"], plan)
        ids = model.tokens(" " + SHORT[r["stage"]]) + [model.eos]
        teacher = model.hidden(vision, prompt, ids[: r["budget"]]).float().cpu().numpy()
        generated, greedy, _ = model.greedy(vision, prompt, r["budget"])
        for vectors in (teacher, greedy):
            # Also train the h0/h1/h2 readouts, upweighting the scheduled dispatch.
            selected = [*vectors, vectors[-1]]
            h.extend(selected)
            base.extend([bases[i]] * len(selected))
            target.extend([r["action"]] * len(selected))
        emit(
            out / "prefix-training.jsonl",
            index=i,
            seed=r["seed"],
            group=r["group"],
            tick=r["tick"],
            budget=r["budget"],
            teacher=ids[: r["budget"]],
            generated=generated,
            plan=plan,
        )
    return (
        torch.tensor(np.stack(h), device="cuda"),
        torch.tensor(np.stack(base), device="cuda"),
        torch.tensor(target, device="cuda"),
    )


def fit_projection(examples, out, seed):
    h, base, target = examples
    w = nn.Parameter(torch.zeros(h.shape[1], 17, device="cuda"))
    opt = torch.optim.Adam([w], lr=0.0003)
    rng = np.random.default_rng(seed)
    for _ in range(8):
        for idx in np.array_split(rng.permutation(len(h)), max(1, len(h) // 64)):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(base[idx] + h[idx] @ w, target[idx])
            loss.backward()
            opt.step()
    result = w.detach().cpu().numpy()
    np.save(out / "projection.npy", result)
    return result


def decisions(model, cnn, w, templates, out):
    folder = DATA / "confirmation"
    for r in json.loads((folder / "cases.json").read_text()):
        img = Image.open(folder / r["rgb"]).convert("RGB")
        assert digest(img.tobytes()) == r["rgb_sha256"]
        count = read_count(img, templates)
        start = perf_counter()
        visual = model.see(img)
        plan_ids, _, _ = model.greedy(visual, long_prompt(count), 32)
        plan_s = perf_counter() - start
        plan = model.decode(plan_ids)
        text = short_prompt(count, r["previous"], plan)
        ids, vectors, times = model.greedy(visual, text, 5)
        base = scores(cnn, img, r["previous"])
        pred = [int(base.argmax())] + [
            int((base + v @ w).argmax()) for v in vectors[:4]
        ]
        # Capture the control with an identical list across both halves of a fork.
        neutral_ids, _, _ = model.greedy(
            visual, short_prompt(count, r["previous"], RECIPE), 5
        )
        if r["seed"] == CONFIRM.start and r["group"] == "reset3":
            extended = (
                model.hidden(visual, text, ids + model.tokens(" changed ending"))
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(
                vectors, extended[: len(vectors)], rtol=0.02, atol=0.04
            )
        emit(
            out / "decisions.jsonl",
            seed=r["seed"],
            group=r["group"],
            rgb=r["rgb_sha256"],
            count=count,
            simulator_count=r["wood"],
            previous=r["previous"],
            stage=r["stage"],
            allowed=r["acceptable"],
            plan=plan,
            plan_ids=plan_ids,
            short=model.decode(ids),
            short_ids=ids,
            fixed_recipe_short=model.decode(neutral_ids),
            actions=pred,
            correct=[a in r["acceptable"] for a in pred],
            plan_s=plan_s,
            prefix_s=times,
        )


def episode(model, cnn, w, templates, env, state, rng, schedule, source, worker):
    frame = image_of(env.get_obs(state))
    episode_start = perf_counter()
    count = read_count(frame, templates)
    visual = model.see(frame)
    if source == "generated":
        plan_ids, _, _ = model.greedy(visual, long_prompt(count), 32)
        plan = model.decode(plan_ids)
    else:
        plan = RECIPE
    plan_end = perf_counter()
    plan_s = plan_end - episode_start
    prev = 0
    tick = 0
    events = []
    previous_dispatch = plan_end
    prefix = []
    group_start = frame
    h = None
    for op in schedule * 32:
        if op == "T":
            # A new observation starts a new short instruction. Consecutive T
            # events extend that same causal prefix; EOS idles remaining T slots.
            if frame is not group_start:
                group_start, prefix = frame, []
                visual = None
            if not prefix:
                count = read_count(frame, templates)
                text = short_prompt(count, prev, plan)
                pending = worker.submit(scores, cnn, frame, prev) if worker else None
                if visual is None:
                    visual = model.see(frame)
                hidden = model.hidden(visual, text, [])[-1]
                token = int(model.net.lm_head(hidden).argmax())
            if not prefix or prefix[-1] != model.eos:
                prefix.append(token)
                hidden = model.hidden(visual, text, prefix)[-1]
                h = hidden.float().cpu().numpy()
                token = int(model.net.lm_head(hidden).argmax())
            continue
        # Every A sees current pixels and the actual previous move, including
        # when a second A uses the last thought vector on a newer game frame.
        base = pending.result() if pending is not None else scores(cnn, frame, prev)
        pending = None
        action = int((base + h @ w).argmax())
        dispatch = perf_counter()
        event = {
            "tick": tick,
            "previous": prev,
            "rgb": digest(frame.tobytes()),
            "thought_rgb": digest(group_start.tobytes()),
            "readout": read_count(frame, templates),
            "simulator_count": int(state.inventory.wood),
            "prefix": prefix.copy(),
            "action": Action(action).name,
            "wait_s": dispatch - previous_dispatch,
            "since_start_s": dispatch - episode_start,
        }
        previous_dispatch = dispatch
        rng, sk = jax.random.split(rng)
        obs, state, _, done, _ = env.step(sk, state, action, env.default_params)
        prev, frame = action, image_of(obs)
        tick += 1
        event.update(
            after=digest(frame.tobytes()),
            success=bool(state.achievements[FLAGS[2].value]),
        )
        events.append(event)
        if done or event["success"] or tick == 32:
            break
    return {
        "plan": plan,
        "source": source,
        "plan_s": plan_s,
        "success": events[-1]["success"],
        "events": events,
        "total_s": perf_counter() - episode_start,
    }


@torch.no_grad()
def rollouts(model, cnn, w, templates, out, arm):
    from concurrent.futures import ThreadPoolExecutor

    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    # Warm compilation before the timed episodes.
    key, rk = jax.random.split(jax.random.key(2000))
    obs, warm = env.reset(rk, env.default_params)
    scores(cnn, image_of(obs), 0)
    jax.block_until_ready(env.step(key, warm, 0, env.default_params))
    schedules = (
        [PRIMARY]
        if arm in ("adapted91", "frozen91")
        else [PRIMARY, "TATA", "TAA", "TTAA"]
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        for seed in range(CONFIRM.start, CONFIRM.start + 4):
            key, rk = jax.random.split(jax.random.key(seed))
            _, reset = env.reset(rk, env.default_params)
            for wood in (0, 3):
                state = with_wood(reset, wood)
                for schedule in schedules:
                    for source in (
                        ("generated", "fixed")
                        if schedule == PRIMARY and arm == "adapted37"
                        else ("generated",)
                    ):
                        profile = (
                            arm == "adapted37"
                            and schedule == PRIMARY
                            and source == "generated"
                        )
                        modes = (
                            (
                                ["serial", "overlap"]
                                if (seed + wood) % 2
                                else ["overlap", "serial"]
                            )
                            if profile
                            else ["serial"]
                        )
                        signature = None
                        for mode in modes:
                            run = episode(
                                model,
                                cnn,
                                w,
                                templates,
                                env,
                                state,
                                key,
                                schedule,
                                source,
                                worker if mode == "overlap" else None,
                            )
                            check = (
                                run["plan"],
                                [
                                    (e["rgb"], e["prefix"], e["action"], e["after"])
                                    for e in run["events"]
                                ],
                            )
                            if signature is not None:
                                assert signature == check
                            signature = check
                            emit(
                                out / "episodes.jsonl",
                                seed=seed,
                                wood=wood,
                                schedule=schedule,
                                mode=mode,
                                **run,
                            )


def main(out):
    raw = np.load(DATA / "train.npz")
    rows = json.loads((DATA / "segments.json").read_text())
    cnn = controller()
    templates = np.load(DATA.parent / "wood-templates.npy").astype(np.float32)
    model = ScheduledPlanner(Image.fromarray(raw["frames"][0]))
    cache, visuals = {}, []
    for frame in raw["frames"]:
        sha = digest(frame.tobytes())
        if sha not in cache:
            cache[sha] = model.see(Image.fromarray(frame)).cpu()
        visuals.append(cache[sha])
    start_stage = {(r["seed"], r["group"]): r["stage"] for r in rows if not r["tick"]}
    emit(
        out / "manifest.jsonl",
        revision=MODEL_REVISION,
        cnn=digest(CNN.read_bytes()),
        train_seeds=sorted({r["seed"] for r in rows}),
        confirm=list(CONFIRM),
        segments=len(rows),
        unique_images=len(cache),
        primary=PRIMARY,
        trainable_modules="last 12 language layers, query and value LoRA",
        rank=8,
        alpha=16,
        repeat_seeds=SEEDS,
    )
    for arm, seed in (("frozen", 37), ("adapted37", 37), ("adapted91", 91)):
        dest = out / arm
        dest.mkdir()
        if arm != "frozen":
            train_language(model, rows, visuals, start_stage, dest, seed)
        examples = action_examples(model, rows, visuals, raw["base"], dest)
        w = fit_projection(examples, dest, seed)
        with torch.no_grad():
            decisions(model, cnn, w, templates, dest)
            rollouts(model, cnn, w, templates, dest, arm)
        if arm != "frozen":
            model.remove_adapter()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
