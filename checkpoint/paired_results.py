"""Build the paired checkpoint tables from returned worker records."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "metrics/partial-plan/PAIRED.md"


def records(job, name):
    path = ROOT / f"jobs/t4-{job}/results" / name
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def stages(rows):
    groups = defaultdict(dict)
    for mode, seed, wood, right in rows:
        pair = groups[mode].setdefault(seed, {})
        assert wood not in pair
        pair[wood] = right
    lines = [
        "| Condition | Zero correct | Three correct | Both correct | Complete pairs |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, maps in groups.items():
        pairs = [p for p in maps.values() if p.keys() == {0, 3}]
        lines.append(
            f"| {mode} | {sum(p[0] for p in pairs)} | {sum(p[3] for p in pairs)} | {sum(all(p.values()) for p in pairs)} | {len(pairs)} |"
        )
    return lines


def render():
    lines = [
        "# Wooden-pickaxe paired results",
        "",
        "[Seed 3000 native replay](REPLAY.md)",
        "",
    ]
    target = {0: "collect wood", 3: "place table"}
    for job, name in [(9, "paired-smol"), (10, "reset"), (10, "confirmation")]:
        rows = records(job, name + ".jsonl")
        if not rows:
            continue
        data = []
        for r in rows:
            if job == 9:
                w = int(r["answer"])
                correct = r["prediction"] == (
                    str(w) if r["mode"].startswith("count") else target[w]
                )
            else:
                w = r["wood"]
                correct = r["stage"]["prediction"] == target[w]
            data.append((r["mode"], r["seed"], w, correct))
        lines += [f"## Job {job} {name}", "", *stages(data), ""]
    selection = records(10, "selection.jsonl")
    if selection:
        lines += [
            "Job 10 selected the pixel reader on the count tie-breaker. All five formats scored zero complete stage pairs on development. The reader returned both counts correctly on all 12 development and all eight confirmation pairs.",
            "",
        ]
    forks = REPORT.parent / "job10-fork-actions.json"
    if forks.exists():
        trials = json.loads(forks.read_text())
        lines += [
            "## Native-image placement forks on seeds 6200–6219",
            "",
            "| Controller | Acceptable opening move | Corrected vs preceding controller | Spoiled | Median incremental prefix time |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, name in enumerate(("CNN", "h0", "h1", "h2")):
            changed = (
                [int(x["correct"][k]) - int(x["correct"][k - 1]) for x in trials]
                if k
                else []
            )
            timing = (
                f"{median(x['seconds'][k - 1] for x in trials) * 1000:.1f} ms"
                if k
                else "—"
            )
            lines.append(
                f"| {name} | {sum(x['correct'][k] for x in trials)}/{len(trials)} | {changed.count(1) if k else '—'} | {changed.count(-1) if k else '—'} | {timing} |"
            )
        lines += [
            "",
            "All 20 openings were reconstructed and verified against their returned frame hashes and previous actions. Equivalent navigation moves were scored with the predeclared milestone test. The second token spoiled nine openings and corrected zero. [Per-map actions](job10-fork-actions.json)",
            "",
        ]
    scene = records(10, "scene.jsonl")
    if scene:
        from .tasks import Action

        labels = {
            r["rgb_sha256"]: r
            for r in json.loads(
                (ROOT / "metrics/decision-audit/dev/cases.json").read_text()
            )
            if r["group"] in ("before", "post")
        }
        lines += [
            "## One wood with the job 10 stage-conditioned expert",
            "",
            "| Scene | Correct stage | Acceptable first move | Both | Maps |",
            "|---|---:|---:|---:|---:|",
        ]
        for group in ("before", "post"):
            sample = []
            for r in scene:
                turn = r["turns"][0]
                label = labels[turn["rgb_sha256"]]
                assert (
                    label["previous"] == turn["prev"]
                    and label["stage"] == turn["teacher"]
                )
                if label["group"] == group:
                    sample.append(
                        (
                            turn["stage"] == turn["teacher"],
                            turn["action"] in label["acceptable"],
                        )
                    )
            lines.append(
                f"| {group} | {sum(a for a, b in sample)} | {sum(b for a, b in sample)} | {sum(a and b for a, b in sample)} | {len(sample)} |"
            )
        lines += [
            "",
            "Job 10 fed the selected stage ID to the gated expert. Job 12 uses the original CNN and token projection.",
            "",
        ]
    for split in ("development", "confirmation"):
        data = [
            (r["view"], r["seed"], r["wood"], r["correct"])
            for r in records(11, f"image-{split}.jsonl")
            if r["query"] == "stage"
        ]
        if data:
            lines += [f"## Job 11 {split} stage choices", "", *stages(data), ""]
    replay = json.loads((REPORT.parent / "trace.json").read_text())
    ordinary = next(
        r
        for r in json.loads((REPORT.parent / "episodes.json").read_text())
        if r["seed"] == 3000 and r["task"] == 0 and not r["paired"]
    )
    replay.append(ordinary)
    for split in ("dev", "confirmation"):
        rows = records(11, f"tokens-{split}.jsonl")
        if not rows:
            continue
        lines += [
            f"## Native token decisions on {split} maps",
            "",
            "| Group | CNN | h0 | h1 | h2 | h2 corrected | h2 spoiled | Median added h2 time (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group in sorted({r["group"] for r in rows}):
            subset = [r for r in rows if r["group"] == group]
            counts = []
            for k in range(4):
                available = [
                    r["predictions"][k]["correct"]
                    for r in subset
                    if len(r["predictions"]) > k
                ]
                counts.append(f"{sum(available)}/{len(available)}")
            complete = [r for r in subset if len(r["predictions"]) == 4]
            delta = [
                int(r["predictions"][3]["correct"])
                - int(r["predictions"][2]["correct"])
                for r in complete
            ]
            delay = (
                f"{1000 * median(r['prefix_increment_s'][2] for r in complete):.1f}"
                if complete
                else "—"
            )
            lines.append(
                "| "
                + " | ".join(
                    [group, *counts, str(delta.count(1)), str(delta.count(-1)), delay]
                )
                + " |"
            )
        lines += [
            "",
            "| Group | CNN → h0 corrected / spoiled | h0 → h1 corrected / spoiled | h1 → h2 corrected / spoiled |",
            "|---|---:|---:|---:|",
        ]
        for group in sorted({r["group"] for r in rows}):
            changes = []
            for k in (1, 2, 3):
                delta = [
                    int(r["predictions"][k]["correct"])
                    - int(r["predictions"][k - 1]["correct"])
                    for r in rows
                    if r["group"] == group and len(r["predictions"]) > k
                ]
                changes.append(f"{delta.count(1)} / {delta.count(-1)}")
            lines.append("| " + " | ".join([group, *changes]) + " |")
        index = {(r["rgb_sha256"], r["previous"]): r for r in rows}
        matches = []
        for run in replay:
            previous = run["teacher_lead_in"][-1] if run["teacher_lead_in"] else "NOOP"
            from .tasks import Action

            for event in run["turns"]:
                if event["op"] == "A":
                    match = index.get((event["frame_sha256"], Action[previous].value))
                    if match:
                        moves = [Action(p["action"]).name for p in match["predictions"]]
                        label = (
                            run["schedule"]
                            if run["teacher_lead_in"]
                            else "ordinary reset"
                        )
                        matches.append(
                            f"- {label}, frame {event['frame']}, CNN/h0/h1/h2 {' / '.join(moves)}"
                        )
                    previous = event["action"]
        lines += [
            "",
            f"{len(matches)} replay actions match on RGB hash and previous action. Fixed-frame probes regenerate the list on that frame.",
            "",
            *matches,
            "",
        ]
    moving = records(11, "moving.jsonl")
    if moving:
        maps = defaultdict(dict)
        for r in moving:
            maps[r["seed"]][r["schedule"]] = r
        lines += [
            "## Native moving-game outcomes",
            "",
            "| Seed | TATA | TTAA | TAA |",
            "|---|---:|---:|---:|",
        ]
        for seed, runs in sorted(maps.items()):
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(seed),
                        *[
                            str(runs[s]["first_success"] or "Miss")
                            if s in runs
                            else "Pending"
                            for s in ("TATA", "TTAA", "TAA")
                        ],
                    ]
                )
                + " |"
            )
        both = [r for r in maps.values() if "TTAA" in r and "TAA" in r]
        delta = [
            int(r["TTAA"]["first_success"] is not None)
            - int(r["TAA"]["first_success"] is not None)
            for r in both
        ]
        lines += [
            "",
            "Values give the action that earned the pickaxe within the 32-action budget.",
            f"Waiting for a second token gained {delta.count(1)} and lost {delta.count(-1)} successes on {len(both)} paired maps.",
            "",
        ]
    pairs = defaultdict(dict)
    for r in records(12, "plan-pairs.jsonl"):
        pairs[r["group"], r["seed"]][r["arm"]] = r
    if pairs:
        lines += [
            "## Pixel-readout plan comparison",
            "",
            "| Start | Maps | Fixed correct move | Generated correct move | Corrected | Spoiled | Both stages correct across each reset/fork pair* | Fixed / generated successes |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for group in ("ordinary", "supplied", "before", "post"):
            subset = [
                arms for (g, _), arms in pairs.items() if g == group and len(arms) == 2
            ]
            valid = [
                [
                    a["turns"][0]["action"] in a["turns"][0]["acceptable"]
                    for a in (arms["fixed"], arms["generated"])
                ]
                for arms in subset
            ]
            partner = {"ordinary": "supplied", "before": "post"}.get(group)
            matched = [
                arms
                for (g, seed), arms in pairs.items()
                if g == group
                and partner
                and len(arms) == 2
                and len(pairs.get((partner, seed), {})) == 2
            ]
            both = [
                sum(
                    all(
                        t["stage_probe"] == t["target_stage"]
                        for t in (
                            r[arm]["turns"][0],
                            pairs[partner, r[arm]["seed"]][arm]["turns"][0],
                        )
                    )
                    for r in matched
                )
                for arm in ("fixed", "generated")
            ]
            goals = [
                sum(x[a]["success"] for x in subset) for a in ("fixed", "generated")
            ]
            stage_pair = " / ".join(map(str, both)) if partner else "—"
            successes = " / ".join(map(str, goals))
            lines.append(
                f"| {group} | {len(subset)} | {sum(a for a, b in valid)} | {sum(b for a, b in valid)} | {valid.count([False, True])} | {valid.count([True, False])} | {stage_pair} | {successes} |"
            )
        lines += [
            "",
            "*Stage-pair entries give fixed then generated counts. Fork outcomes cover one action. Ordinary and supplied outcomes cover up to 32 actions.",
            "",
        ]
        rows = [r for arms in pairs.values() for r in arms.values()]
        lines += [
            "### One-wood decisions",
            "",
            "| Map | Scene | Target stage | Fixed stage / move | Generated stage / move |",
            "|---|---|---|---|---|",
        ]
        for (group, seed), arms in sorted(
            pairs.items(), key=lambda item: item[0][::-1]
        ):
            if group not in ("before", "post") or len(arms) != 2:
                continue
            fixed, generated = [
                arms[name]["turns"][0] for name in ("fixed", "generated")
            ]
            assert fixed["rgb"] == generated["rgb"]
            lines.append(
                f"| {seed} | {group} | {fixed['target_stage']} | {fixed['stage_probe']} / {fixed['action']} | {generated['stage_probe']} / {generated['action']} |"
            )
        lines += [
            "",
            "[Actual lists, token IDs, observations and episode outcomes](../../jobs/t4-12/results/plan-pairs.jsonl)",
            "",
        ]
        checks = [
            t["count"] == t["simulator_count"] for r in rows for t in r["turns"]
        ] + [r["final_count"] == r["final_simulator_count"] for r in rows]
        times = [r["plan_s"] for r in rows if r["arm"] == "generated"]
        lines += [
            f"Pixel counts matched on {sum(checks)}/{len(checks)} observations, including terminal frames. Median generated-list time was {median(times):.3f} s. The fixed list required zero model calls.",
            "",
        ]
    profile = records(13, "overlap.jsonl")
    if profile:
        lines += [
            "## Inference timing on the pixel-readout controller",
            "",
            "| Frame | Timing pairs | Serial median | Overlap median | Median paired saving |",
            "|---|---:|---:|---:|---:|",
        ]
        for scene in ("reset0", "reset3"):
            trials = defaultdict(dict)
            for r in profile:
                if r["scene"] == scene:
                    trials[r["repeat"]][r["mode"]] = r
            trials = [pair for pair in trials.values() if len(pair) == 2]
            serial = [pair["serial"]["total_s"] for pair in trials]
            overlap = [pair["overlap"]["total_s"] for pair in trials]
            diff = [a - b for a, b in zip(serial, overlap, strict=True)]
            lines.append(
                f"| {scene} | {len(trials)} | {median(serial) * 1000:.1f} ms | {median(overlap) * 1000:.1f} ms | {median(diff) * 1000:.1f} ms |"
            )
        lines += [
            "",
            "Ten warmed pairs per seed-3008 frame used alternating run order. Each call encoded the frame anew. The CPU CNN and T4 short-token branch ran concurrently, then combined scores before dispatch. The runner checked the token, action and logits against the reference on every run. Timings exclude reset-list generation and game stepping. [Timing records](../../jobs/t4-13/results/overlap.jsonl)",
            "",
        ]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    render()
