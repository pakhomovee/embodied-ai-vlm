"""Compare complete v2 and FiLM HPC runs on their shared held-out trials."""

import json
from pathlib import Path

WORK = Path("/work/ullmann4/embodied-ai-vlm")
V2_JOB = "1989154"
FILM_JOB = "1993528"
V2_RUN = WORK / "ppo-rnn-goal-v2" / "runs" / V2_JOB
FILM_RUN = WORK / "ppo-rnn-goal-film" / "runs" / FILM_JOB


def load_run(directory, architecture):
    metrics = json.loads((directory / "metrics.json").read_text())
    config = metrics["config"]
    if config["architecture"] != architecture:
        raise ValueError(f"Expected {architecture} metrics in {directory}")
    rounds = [row["round"] for row in metrics["rounds"]]
    if rounds != list(range(1, config["live_rounds"] + 1)):
        raise ValueError(f"Incomplete training in {directory}")
    evaluations = [row["round"] for row in metrics["evaluation_history"]]
    interval = config["eval_every_rounds"]
    if evaluations != list(range(interval, config["live_rounds"] + 1, interval)):
        raise ValueError(f"Incomplete evaluation in {directory}")
    return metrics


def rate(row, policy):
    low, high = row[f"{policy}_wilson_95"]
    return f"{row[f'{policy}_successes']}/{row['trials']} ({row[f'{policy}_rate']:.1%}, {low:.1%}–{high:.1%})"


def compare(v2, film):
    ignored = {"out", "architecture"}
    if ({key: value for key, value in v2["config"].items() if key not in ignored}
            != {key: value for key, value in film["config"].items() if key not in ignored}):
        raise ValueError("Training settings differ")
    for field in ("goal_ids", "held_out_episodes"):
        if v2[field] != film[field]:
            raise ValueError(f"Mismatched {field}")

    v2_evals, film_evals = v2["evaluation_history"], film["evaluation_history"]
    lines = [
        "# v2 vs. FiLM",
        "",
        f"Slurm jobs {V2_JOB} (concatenation) and {FILM_JOB} (FiLM).",
        "Success rates use the same held-out evaluation seed and episode split.",
        "Parentheses show the rate and its 95% Wilson interval.",
        "",
        "| Round | v2 | FiLM | FiLM − v2 (pp) | Neutral expert |",
        "|---:|---:|---:|---:|---:|",
    ]
    for control, variant in zip(v2_evals, film_evals, strict=True):
        if any(control[key] != variant[key] for key in ("round", "update", "trials", "neutral_successes")):
            raise ValueError(f"Evaluation mismatch at round {control['round']}")
        control_counts = {goal: row["trials"] for goal, row in control["per_goal"].items()}
        variant_counts = {goal: row["trials"] for goal, row in variant["per_goal"].items()}
        if control_counts != variant_counts:
            raise ValueError(f"Per-goal trial counts differ at round {control['round']}")
        delta = 100 * (variant["conditioned_rate"] - control["conditioned_rate"])
        lines.append(
            f"| {control['round']} | {rate(control, 'conditioned')} | "
            f"{rate(variant, 'conditioned')} | {delta:+.1f} | {rate(control, 'neutral')} |"
        )

    v2_best = max(v2_evals, key=lambda row: row["conditioned_rate"])
    film_best = max(film_evals, key=lambda row: row["conditioned_rate"])
    lines.extend([
        "",
        f"Best observed v2 rate was {v2_best['conditioned_rate']:.1%} at round {v2_best['round']}. "
        f"Best observed FiLM rate was {film_best['conditioned_rate']:.1%} at round {film_best['round']}.",
        "",
        "## Per-goal results at the final round",
        "",
        "| Goal | v2 successes | FiLM successes | FiLM − v2 (pp) |",
        "|---|---:|---:|---:|",
    ])
    for goal, goal_id in v2["goal_ids"].items():
        key = str(goal_id)
        if key in v2_evals[-1]["per_goal"]:
            control = v2_evals[-1]["per_goal"][key]
            variant = film_evals[-1]["per_goal"][key]
            delta = 100 * (variant["rate"] - control["rate"])
            lines.append(
                f"| {goal} | {control['successes']}/{control['trials']} | "
                f"{variant['successes']}/{variant['trials']} | {delta:+.1f} |"
            )
    lines.extend([
        "",
        "Both runs used one training seed. The Wilson intervals describe each rate individually.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    report = compare(load_run(V2_RUN, "v2"), load_run(FILM_RUN, "film"))
    (FILM_RUN / "comparison.md").write_text(report)
    print(report)
