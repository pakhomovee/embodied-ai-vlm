"""Summarize one complete set of task and seed pairs."""
from collections import Counter
import json


def report(output, policy, tasks, seeds, normalized, renderer):
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    expected = Counter((t, s) for t in tasks for s in seeds)
    if Counter((r["task"], r["seed"]) for r in rows) != expected:
        raise ValueError("Missing, unexpected or duplicate task/seed pair")
    lines = [
        f"# {output.name.replace('_', ' ').capitalize()} benchmark",
        "",
        f"Tested `{policy.name}` with the [benchmark runner](../BENCHMARKS.md) on "
        f"station_8490 using {'normalized' if normalized else 'degree'} commands. "
        f"Each task used seeds {', '.join(map(str, seeds))}. SAPIEN rendered the camera images with {renderer}.",
        "",
        "## Results",
        "",
        "| Task | Successes | Rate | Other outcomes |",
        "| --- | ---: | ---: | --- |",
    ]
    for task in (*tasks, "overall"):
        group = [r for r in rows if task == "overall" or r["task"] == task]
        counts = Counter(r["result"] for r in group)
        successes = counts.pop("success", 0)
        other = ", ".join(f"{key} ({n})" for key, n in sorted(counts.items()))
        lines.append(f"| {task.title()} | {successes}/{len(group)} | "
                     f"{successes / len(group):.1%} | {other or '—'} |")
    lines += ["", "Only simulator success counts as a pass. Errors count as unsuccessful trials.",
              "", "## Episodes", "", "[Raw results](results.jsonl) include wall time in seconds.",
              "", "| Task | Seed | Steps | Outcome |", "| --- | ---: | ---: | --- |"]
    for r in sorted(rows, key=lambda r: (tasks.index(r["task"]), r["seed"])):
        outcome = r.get("error", r["result"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['task'].title()} | {r['seed']} | {r['steps']} | {outcome} |")
    path = output / (output.name.upper() + "_BENCHMARK.md")
    path.write_text("\n".join(lines) + "\n")
    print(path)
