"""Run frozen-model tests on the single worker. T consumes one greedy token."""

import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer
from craftax.craftax_env import make_craftax_env_from_name
from PIL import Image

from .bc import ROOT
from .decision_audit import OUT, W, controller, digest, save, scores, top
from .decision_cases import cases
from .image_formats import PIXEL, trials
from .paired_decision import with_wood
from .planner import GOALS, MODEL, MODEL_REVISION, Planner
from .tasks import FLAGS, Action, decide, image_of

LIST_PROMPT = GOALS[0] + " Give a short list of subgoals."


def measured(model, fn, *args):
    model.torch.cuda.synchronize()
    start = perf_counter()
    result = fn(*args)
    model.torch.cuda.synchronize()
    return result, perf_counter() - start


def stop(model, token):
    eos = model.net.generation_config.eos_token_id
    return token in (eos if isinstance(eos, list) else [eos])


def prediction(values, allowed):
    return {
        "top": top(values),
        "correct": int(values.argmax()) in allowed,
        "action": int(values.argmax()),
    }


def evaluate(model, cnn, w, folder, out, split):
    rows = json.loads((folder / "cases.json").read_text())
    summary = []
    with (out / f"tokens-{split}.jsonl").open("x", buffering=1) as log:
        for i, row in enumerate(rows):
            img = Image.open(folder / row["rgb"]).convert("RGB")
            assert digest(img.tobytes()) == row["rgb_sha256"]
            plan, list_s = measured(model, model.generate, img, LIST_PROMPT, 20)
            text = (
                GOALS[0]
                + " Planned subgoals: "
                + plan
                + ". Begin the current instruction."
            )
            ids = []
            base, cnn_s = measured(model, scores, cnn, img, row["previous"])
            allowed = row["acceptable"]
            pred = [prediction(base, allowed)]
            hidden = []
            latency = []
            processing = []
            vectors_read = []
            next_id = None
            # prefix caches image features on the first call for this PIL object.
            for length in range(3):
                if length:
                    if stop(model, next_id):
                        break
                    ids.append(next_id)
                model.prompt_seconds = 0.0
                (vectors, next_id), seconds = measured(
                    model, model.prefix, img, 0, plan, ids
                )
                h = vectors[-1]
                hidden.append(h.copy())
                correction = h @ w
                action_scores, dispatch_s = measured(
                    model,
                    lambda img=img, prev=row["previous"], h=h: (
                        scores(cnn, img, prev) + h @ w
                    ),
                )
                pred.append(prediction(action_scores, allowed))
                vectors_read.append(
                    {
                        "delta": correction.tolist(),
                        "raw": action_scores.tolist(),
                        "expert_s": dispatch_s,
                    }
                )
                latency.append(seconds)
                processing.append(model.prompt_seconds)
            replay = None
            if i < 3:
                # Force a new vision pass, retain only the earlier positions.
                (again, _), seconds = measured(
                    model, model.prefix, img.copy(), 0, plan, ids
                )
                diffs = [
                    float(np.max(np.abs(a - b)))
                    for a, b in zip(hidden, again, strict=True)
                ]
                np.testing.assert_allclose(hidden, again, atol=0.04, rtol=0.02)
                replay = {"seconds": seconds, "max_abs_by_prefix": diffs}
            detail = dict(
                **row,
                model=MODEL,
                revision=MODEL_REVISION,
                plan=plan,
                prompt=text,
                prompt_ids=model._prefix_inputs["input_ids"][0].tolist()
                if i == 0
                else None,
                ids=ids,
                pieces=[model.tokenizer.decode([v]) for v in ids],
                stop_id=next_id if stop(model, next_id) else None,
                predictions=pred,
                base=base.tolist(),
                prefix_scores=vectors_read,
                cnn_s=cnn_s,
                list_s=list_s,
                prefix_increment_s=latency,
                prompt_processing_s=processing,
                observation_to_action_s=[
                    list_s + sum(latency[: n + 1]) + v["expert_s"]
                    for n, v in enumerate(vectors_read)
                ],
                replay=replay,
            )
            print(json.dumps(detail), file=log)
            summary.append(detail)
    # Resample whole maps, preserving the pairing of h1 and h2.
    report = {}
    for group in sorted({r["group"] for r in summary}):
        group_rows = [r for r in summary if r["group"] == group]
        complete = [r["predictions"] for r in group_rows if len(r["predictions"]) == 4]
        totals = [
            sum(
                len(r["predictions"]) > k and r["predictions"][k]["correct"]
                for r in group_rows
            )
            for k in range(4)
        ]
        delta = np.array(
            [int(p[3]["correct"]) - int(p[2]["correct"]) for p in complete]
        )
        report[group] = {
            "maps": len(group_rows),
            "eligible": len(complete),
            "correct_by_available_prefix": totals,
            "available": [
                sum(len(r["predictions"]) > k for r in group_rows) for k in range(4)
            ],
            "corrected": int((delta > 0).sum()),
            "spoiled": int((delta < 0).sum()),
            "same_action": sum(p[2]["action"] == p[3]["action"] for p in complete),
            "paired_delta_95": np.percentile(
                np.random.default_rng(29).choice(delta, (4000, len(delta))).mean(1),
                [2.5, 97.5],
            ).tolist()
            if len(delta)
            else None,
        }
    save(out / f"tokens-{split}-summary.json", report)


def moving(model, cnn, w, out):
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    with (out / "moving.jsonl").open("x", buffering=1) as log:
        for seed in range(3008, 3016):
            rng, rk = jax.random.split(jax.random.key(seed))
            obs, reset = env.reset(rk, env.default_params)
            first = image_of(obs)
            plan = model.generate(first, LIST_PROMPT, 20)
            for schedule in ("TATA", "TTAA", "TAA"):
                frame, state, key, prev = first.copy(), reset, rng, 0
                ids, events = [], []
                h = None
                token_count = 0
                last_t = -1
                actions = 0
                first_success = None
                for op in schedule * 16:
                    sha = digest(frame.tobytes())
                    if op == "T":
                        # Refresh on a changed frame. No past_key_values are retained.
                        (_, token), choose_s = measured(
                            model, model.prefix, frame, 0, plan, ids
                        )
                        token_count += 1
                        ids.append(token)
                        (vectors, _), consume_s = measured(
                            model, model.prefix, frame, 0, plan, ids
                        )
                        h = vectors[-1]
                        events.append(
                            {
                                "op": op,
                                "tick": actions,
                                "rgb": sha,
                                "refresh": last_t != actions,
                                "ids": ids.copy(),
                                "text": model.tokenizer.decode(ids),
                                "choose_s": choose_s,
                                "consume_s": consume_s,
                            }
                        )
                        last_t = actions
                        if stop(model, token):
                            ids.clear()
                    else:
                        stage, teacher = decide(state, 0)
                        prev = int((scores(cnn, frame, prev) + h @ w).argmax())
                        key, sk = jax.random.split(key)
                        obs, state, _, done, _ = env.step(
                            sk, state, prev, env.default_params
                        )
                        frame = image_of(obs)
                        actions += 1
                        goal = bool(state.achievements[FLAGS[2].value])
                        if goal and first_success is None:
                            first_success = actions
                        events.append(
                            {
                                "op": op,
                                "tick": actions - 1,
                                "thought_frame": last_t,
                                "rgb": sha,
                                "after": digest(frame.tobytes()),
                                "action": Action(prev).name,
                                "stage": stage,
                                "teacher": teacher.name,
                                "success": goal,
                                "wood": int(state.inventory.wood),
                            }
                        )
                        if done:
                            break
                print(
                    json.dumps(
                        {
                            "seed": seed,
                            "plan": plan,
                            "schedule": schedule,
                            "first_success": first_success,
                            "actions": actions,
                            "tokens": token_count,
                            "budget_complete": actions == 32
                            and len(events) == len(schedule) * 16,
                            "events": events,
                        }
                    ),
                    file=log,
                )


def main(out, phase):
    model = Planner()
    save(
        out / f"loaded-{phase}.json",
        {
            "backbone": model.net.config.name_or_path,
            "revision": getattr(model.net.config, "_commit_hash", None),
            "architecture": type(model.net).__name__,
            "processor": type(model.processor).__name__,
            "image_processor": model.processor.image_processor.to_dict(),
            "model_config": model.net.config.to_dict(),
            "generation": model.net.generation_config.to_dict(),
        },
    )
    original_prompt = model.prompt

    def timed_prompt(*args):
        result, model.prompt_seconds = measured(model, original_prompt, *args)
        return result

    model.prompt = timed_prompt
    # Separate image selection from the native-format token experiment.
    if phase == "images":
        all_views = (*PIXEL, "hud", "given", "rule")
        trials(model, out, OUT / "dev", range(3000, 3008), all_views, "replication")
        results = trials(
            model, out, OUT / "dev", range(3008, 3020), all_views, "development"
        )
        best = max(PIXEL, key=lambda name: results[name]["stage"]["pairs"])
        save(out / "format-choice.json", {"format": best, "token_primary": "native"})
        fmt = out / "format-confirmation"
        fmt.mkdir()
        env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
        native = jax.jit(env.get_obs)
        high = jax.jit(make_craftax_pixel_renderer(16))
        for seed in range(6400, 6408):
            _, rk = jax.random.split(jax.random.key(seed))
            _, state = env.reset(rk, env.default_params)
            for wood in (0, 3):
                clone = with_wood(state, wood)
                assert decide(clone, 0)[0] == int(wood == 3)
                image_of(native(clone)).save(fmt / f"{seed}-reset{wood}.png")
                image_of(high(clone) / 255).save(fmt / f"{seed}-reset{wood}-16px.png")
        trials(model, out, fmt, range(6400, 6408), [best], "confirmation")
        return
    cnn = controller()
    w = np.load(W)
    warm = Image.open(OUT / "dev/3000-reset0.png")
    plan = model.generate(warm, LIST_PROMPT, 20)
    ids = []
    for _ in range(3):
        _, t = model.prefix(warm, 0, plan, ids)
        ids.append(t)
    scores(cnn, warm, 0)
    if phase == "moving":
        moving(model, cnn, w, out)
        return
    old = json.loads((OUT / "cached-decision.json").read_text())
    with np.load(ROOT / old["cache"]) as shard:
        frame = Image.fromarray(shard["rgb"][old["index"]])
        initial_frame = Image.fromarray(shard["rgb"][0])
        assert int(shard["tick"][0]) == 0 and int(shard["seed"][0]) == old["seed"]
        regenerated = model.generate(initial_frame, LIST_PROMPT, 20)
        vectors, _ = model.prefix(frame, 0, regenerated, old["ids"])
        archived = shard["hidden"][old["index"]].astype(np.float32)
        save(
            out / "cache-replay.json",
            {
                "regenerated_list": regenerated,
                "max_abs": float(np.max(np.abs(vectors[-1] - archived))),
                "original_list_logged": False,
                "combined_top3": top(np.array(old["base"]) + vectors[-1] @ w),
            },
        )
    evaluate(model, cnn, w, OUT / "dev", out, "dev")
    held = out / "token-confirmation"
    cases(held, range(6500, 6508))
    evaluate(model, cnn, w, held, out, "confirmation")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]), sys.argv[2])
