"""Frozen image-conditioned planning and causal partial-state action adapter (T4)."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

# Leave GPU memory for Torch. One live Craftax environment and the small action
# network use the CPU for this first scheduling experiment.
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image, ImageDraw
from .tasks import Action, STAGES, FLAGS, decide, image_of
from .bc import initial, sequences, serialization, ROOT
from .collect import SPLITS
from craftax.craftax_env import make_craftax_env_from_name

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
MODEL_REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
GOALS = ["Make a wooden pickaxe.", "Make a stone pickaxe."]


class Planner:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REVISION)
        # Use the pinned model processor unchanged, matching the recorded features.
        self._frame = self._prompt_text = self._prefix_inputs = None
        self.net = (
            AutoModelForVision2Seq.from_pretrained(
                MODEL, revision=MODEL_REVISION, torch_dtype=torch.float16
            )
            .to("cuda")
            .eval()
        )
        self.net.requires_grad_(False)
        self.tokenizer = self.processor.tokenizer

    def prompt(self, frame, text):
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text}],
            }
        ]
        inputs = self.processor(
            text=self.processor.apply_chat_template(
                messages, add_generation_prompt=True
            ),
            images=[frame],
            return_tensors="pt",
        )
        return inputs.to("cuda", dtype=self.torch.float16)

    def generate(self, frame, text, n):
        inputs = self.prompt(frame, text)
        with self.torch.inference_mode():
            ids = self.net.generate(**inputs, max_new_tokens=n, do_sample=False)
        return self.tokenizer.decode(
            ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )

    def instruction(self, frame, task):
        # Score complete allowed instructions by mean conditional log likelihood.
        inputs = self.prompt(
            frame,
            GOALS[task] + " Select the next subgoal. Choices: " + ", ".join(STAGES),
        )
        return int(np.argmax(self._choice_scores(inputs, STAGES)))

    def choice_scores(self, frame, prompt, choices):
        return self._choice_scores(self.prompt(frame, prompt), choices)

    def _choice_scores(self, inputs, choices):
        # The first forward pass encodes the image once. Every candidate sees
        # the identical observation, without six independent vision passes.
        scores = []
        base = dict(inputs)
        with self.torch.inference_mode():
            base["image_hidden_states"] = self.net.get_image_features(
                base.pop("pixel_values"), base.pop("pixel_attention_mask", None)
            )
        for choice in choices:
            ids = self.tokens(choice)
            out = self.forward(base, ids)
            start = base["input_ids"].shape[1] - 1
            lp = out.logits[0, start : start + len(ids)].float().log_softmax(-1)
            scores.append(float(lp[range(len(ids)), ids].mean()))
        return scores

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def forward(self, inputs, ids):
        args = dict(inputs)
        extra = self.torch.tensor(
            [ids], device=args["input_ids"].device, dtype=self.torch.long
        )
        args["input_ids"] = self.torch.cat([args["input_ids"], extra], dim=1)
        args["attention_mask"] = self.torch.cat(
            [args["attention_mask"], self.torch.ones_like(extra)], dim=1
        )
        with self.torch.inference_mode():
            return self.net(**args, output_hidden_states=True, use_cache=False)

    def prefix(self, frame, task, plan, ids):
        text = (
            GOALS[task]
            + " Planned subgoals: "
            + plan
            + ". Begin the current instruction."
        )
        if frame is not self._frame or text != self._prompt_text:
            inputs = dict(self.prompt(frame, text))
            with self.torch.inference_mode():
                inputs["image_hidden_states"] = self.net.get_image_features(
                    inputs.pop("pixel_values"), inputs.pop("pixel_attention_mask", None)
                )
            self._frame, self._prompt_text, self._prefix_inputs = frame, text, inputs
        result = self.forward(self._prefix_inputs, ids)
        start = self._prefix_inputs["input_ids"].shape[1] - 1
        vectors = result.hidden_states[-1][0, start:].float().cpu().numpy()
        return vectors, int(result.logits[0, -1].argmax())


def cached(args):
    planner = Planner()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cache = []
    rng = np.random.default_rng(881)
    count = 0
    checks = []
    for episode in sequences("train"):
        task = int(episode["task"][0])
        plan = planner.generate(
            Image.fromarray(episode["rgb"][0]),
            GOALS[task] + " Give a short list of subgoals.",
            20,
        )
        for i, rgb in enumerate(episode["rgb"]):
            frame = Image.fromarray(rgb)
            ids = planner.tokens(STAGES[episode["label_stage"][i]])[:4]
            length = int(rng.integers(len(ids) + 1))
            features, _ = planner.prefix(frame, task, plan, ids)
            if count < 3:
                alternate, _ = planner.prefix(
                    frame,
                    task,
                    plan,
                    ids[:length] + planner.tokens(" different ending"),
                )
                checks.append(
                    dict(
                        seed=int(episode["seed"][i]),
                        tick=i,
                        prefix=length,
                        max_abs_delta=float(
                            np.max(
                                np.abs(features[: length + 1] - alternate[: length + 1])
                            )
                        ),
                    )
                )
                np.testing.assert_allclose(
                    features[: length + 1],
                    alternate[: length + 1],
                    atol=0.04,
                    rtol=0.02,
                )
            cache.append(
                (
                    rgb,
                    episode["previous"][i],
                    task,
                    episode["action"][i],
                    features[length].astype(np.float16),
                    episode["seed"][i],
                    i,
                    length,
                )
            )
            count += 1
            if len(cache) == 128 or count == args.examples:
                np.savez_compressed(
                    out / f"prefix-{count:06}.npz",
                    **dict(
                        zip(
                            [
                                "rgb",
                                "prev",
                                "task",
                                "action",
                                "hidden",
                                "seed",
                                "tick",
                                "prefix_length",
                            ],
                            map(np.asarray, zip(*cache)),
                        )
                    ),
                )
                cache.clear()
            if count == args.examples:
                (out / "suffix-checks.json").write_text(json.dumps(checks, indent=1))
                return
    if cache:
        raise ValueError("Choose a feature budget within the available dataset")


def expert_weights(args, kind):
    state = initial(kind, 7)
    return serialization.from_bytes(state, (args.expert / "state.msgpack").read_bytes())


def fit(args):
    # The pretrained visual policy already maps its encoder, task and previous
    # action to logits. Train an additive hidden-state projection on those logits.
    base = expert_weights(args, "cnn")
    files = sorted(args.out.glob("prefix-*.npz"))
    if not files:
        raise ValueError("Cache planner features before fitting")
    rng = np.random.default_rng(123)
    opt = optax.adam(0.001)

    @jax.jit
    def update(w, os_, lp, h, a):
        def loss(w):
            return optax.softmax_cross_entropy_with_integer_labels(lp + h @ w, a).mean()

        updates, os_ = opt.update(jax.grad(loss)(w), os_, w)
        return optax.apply_updates(w, updates), os_

    w = None
    for epoch in range(8):
        for f in rng.permutation(files):
            with np.load(f) as d:
                lp, _ = base.apply_fn(
                    base.params,
                    d["rgb"],
                    d["prev"],
                    d["task"],
                    d["task"],
                    jnp.zeros((len(d["rgb"]), 128)),
                )
                h = d["hidden"].astype(np.float32)
                if w is None:
                    w = jnp.zeros((h.shape[1], 17))
                    state = opt.init(w)
                for idx in np.array_split(
                    rng.permutation(len(h)), max(1, len(h) // 32)
                ):
                    w, state = update(w, state, lp[idx], h[idx], d["action"][idx])
    np.save(args.out / "projection.npy", np.asarray(w))


def play(args):
    planner = Planner()
    completed = args.command == "completed"
    base = expert_weights(args, "expert" if completed else "cnn")
    w = None if completed else np.load(args.out / "projection.npy")
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    runs = []
    movies = []
    seeds = [args.seed] if args.command == "trace" else SPLITS["dev"][: args.maps]
    for seed in seeds:
        for task, paired, schedule in (
            [(t, p, None) for t, p in [(0, False), (1, False), (0, True)]]
            if completed
            else (
                [(0, False, "TATATATA"), (0, False, "TTAATTAA")]
                if args.command == "trace"
                else [(0, False, "TA" * 32), (1, False, "TA" * 72)]
            )
        ):
            key, rk = jax.random.split(jax.random.key(seed))
            obs, s = env.reset(rk, env.default_params)
            if paired:
                s = s.replace(inventory=s.inventory.replace(wood=np.int32(3)))
                obs = jax.jit(env.get_obs)(s)
            lead_in = []
            if args.command == "trace":
                # Select a teacher-reached decision scene with wood and an open
                # placement cell. All four scheduled actions come from the model.
                for _ in range(32):
                    stage, action = decide(s, task)
                    if stage == 1:
                        break
                    key, sk = jax.random.split(key)
                    obs, s, _, done, _ = env.step(
                        sk, s, action.value, env.default_params
                    )
                    if bool(done):
                        raise ValueError("Game ended during teacher initialization")
                    lead_in.append(action.name)
                if stage != 1:
                    raise ValueError("Trace seed did not reach the placement decision")
            frame = image_of(obs)
            plan_start = time.perf_counter()
            plan = (
                ""
                if completed
                else planner.generate(
                    frame, GOALS[task] + " Give a short list of subgoals.", 20
                )
            )
            list_seconds = time.perf_counter() - plan_start
            ids = []
            prev = Action[lead_in[-1]].value if lead_in else 0
            frame_id = subgoal = 0
            turns = []
            images = [frame]
            hidden = None
            start = time.perf_counter()
            observed = 0.0
            for op in schedule or "A" * (72 if task else 32):
                before = time.perf_counter() - start
                digest = hashlib.sha256(np.asarray(frame).tobytes()).hexdigest()
                if args.command == "trace":
                    frame.save(args.out / f"{schedule}-frame-{frame_id}.png")
                if op == "T":
                    if args.command == "episodes" and frame_id % 4 == 0:
                        ids.clear()
                    _, token = planner.prefix(frame, task, plan, ids)
                    selected_at = time.perf_counter() - start
                    ids.append(token)
                    hidden = planner.prefix(frame, task, plan, ids)[0][-1]
                    turns.append(
                        dict(
                            op=op,
                            frame=frame_id,
                            tokens=ids.copy(),
                            frame_sha256=digest,
                            text=planner.tokenizer.decode(ids),
                            token_available=selected_at,
                            vector_available=time.perf_counter() - start,
                            begin=before,
                            observation_time=observed,
                        )
                    )
                    continue
                if completed and frame_id % 4 == 0:
                    subgoal = planner.instruction(frame, task)
                logits, _ = base.apply_fn(
                    base.params,
                    np.asarray(frame)[None],
                    jnp.array([prev]),
                    jnp.array([task]),
                    jnp.array([subgoal]),
                    jnp.zeros((1, 128)),
                )
                logits = np.asarray(logits[0])
                without_plan = int(logits.argmax())
                if hidden is not None:
                    logits = logits + hidden @ w
                prev = int(logits.argmax())
                preceding = s
                dispatch = time.perf_counter() - start
                key, sk = jax.random.split(key)
                obs, s, _, done, _ = env.step(sk, s, prev, env.default_params)
                frame = image_of(obs)
                turns.append(
                    dict(
                        op=op,
                        frame=frame_id,
                        tokens=ids.copy(),
                        flags_after=np.asarray(s.achievements)[
                            [flag.value for flag in FLAGS]
                        ].tolist(),
                        action=Action(prev).name,
                        action_without_prefix=Action(without_plan).name
                        if hidden is not None
                        else None,
                        begin=before,
                        frame_sha256=digest,
                        text=planner.tokenizer.decode(ids),
                        dispatch=dispatch,
                        observation_time=observed,
                        subgoal=subgoal if completed else None,
                    )
                )
                if args.command == "trace":
                    turns[-1]["diagnostic_stage_before"] = STAGES[
                        decide(preceding, task)[0]
                    ]
                    turns[-1]["diagnostic_stage_after"] = (
                        "goal achieved"
                        if bool(s.achievements[FLAGS[4 if task else 2].value])
                        else STAGES[decide(s, task)[0]]
                    )
                frame_id += 1
                observed = time.perf_counter() - start
                if args.command == "trace":
                    images.append(frame)
                achieved = bool(s.achievements[FLAGS[4 if task else 2].value])
                if bool(done) or (args.command != "trace" and achieved):
                    break
            if args.command == "trace":
                if "".join(event["op"] for event in turns) != schedule:
                    raise RuntimeError("Native game ended before the schedule finished")
                frame.save(args.out / f"{schedule}-frame-{frame_id}.png")
            runs.append(
                dict(
                    teacher_lead_in=lead_in,
                    initial_plan_s=list_seconds,
                    seed=seed,
                    task=task,
                    paired=paired,
                    schedule=schedule,
                    plan=plan,
                    source=MODEL,
                    model_revision=MODEL_REVISION,
                    success=bool(s.achievements[FLAGS[4 if task else 2].value]),
                    turns=turns,
                )
            )
            with (args.out / f"{args.command}-progress.jsonl").open("a") as log:
                log.write(json.dumps(runs[-1]) + "\n")
            if args.command == "trace":
                movies.append(images)
    (args.out / f"{args.command}.json").write_text(json.dumps(runs, indent=1))
    if movies:
        panels = []
        for t in range(max(map(len, movies))):
            panel = Image.new("RGB", (378, 215))
            for j, m in enumerate(movies):
                panel.paste(
                    m[min(t, len(m) - 1)].resize((189, 189), Image.Resampling.NEAREST),
                    (j * 189, 24),
                )
                ImageDraw.Draw(panel).text(
                    (j * 189 + 3, 4), runs[j]["schedule"] + f" step {t}"
                )
            panels.append(panel)
        panels[0].save(
            args.out / "schedules.gif",
            save_all=True,
            append_images=panels[1:],
            duration=450,
            loop=0,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "command",
        choices=[
            "cache",
            "fit",
            "trace",
            "episodes",
            "completed",
            "probe",
            "recognize",
        ],
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--maps", type=int, choices=range(1, 21), default=20)
    p.add_argument("--examples", type=int, default=512)
    p.add_argument("--expert", type=Path, default=ROOT / "jobs/cnn")
    p.add_argument("--seed", type=int, default=3000, choices=SPLITS["dev"])
    args = p.parse_args()
    if args.command == "recognize":
        from .perception import score

        score(Planner(), ROOT / "metrics/perception-inputs", args.out)
    elif args.command == "probe":
        planner = Planner()
        args.out.mkdir(parents=True, exist_ok=True)
        rows = []
        for e in sequences("dev"):
            if e["seed"][0] >= 3005:
                break
            for t in [0, len(e["tick"]) - 1]:
                img = Image.fromarray(e["rgb"][t])
                prompt = "Describe visible trees and any crafting table. How much wood is in the inventory?"
                rows.append(
                    dict(
                        seed=int(e["seed"][t]),
                        task=int(e["task"][t]),
                        paired=bool(e["paired"][t]),
                        tick=t,
                        answer=planner.generate(img, prompt, 40),
                    )
                )
                img.save(args.out / f"{len(rows)}.png")
        (args.out / "probe.json").write_text(json.dumps(rows, indent=1))
    elif args.command == "cache":
        cached(args)
    elif args.command == "fit":
        fit(args)
    else:
        play(args)
