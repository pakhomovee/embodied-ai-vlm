"""Summarize matched action, language, and timing results after the worker returns."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

from .schedule_data import DATA, PRIMARY, SHORT, STEPS


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def hit(rows, k):
    present = [r["correct"][k] for r in rows if len(r["correct"]) > k]
    return f"{sum(present)}/{len(present)}"


def edits(rows, a, b):
    diffs = [
        int(r["correct"][b]) - int(r["correct"][a])
        for r in rows
        if len(r["correct"]) > max(a, b)
    ]
    return f"{diffs.count(1)} / {diffs.count(-1)}"


def summarize(result, intervention=None):
    arms = ("frozen", "adapted37", "adapted91")
    data = {arm: read(result / arm / "decisions.jsonl") for arm in arms}
    episodes = {arm: read(result / arm / "episodes.jsonl") for arm in arms}
    manifest = read(result / "manifest.jsonl")[0]
    keys = [
        [(r["seed"], r["rgb"], r["previous"], r["allowed"]) for r in data[arm]]
        for arm in arms
    ]
    assert keys[0] == keys[1] == keys[2] and len(keys[0]) == 48
    elapsed = json.loads((result / "ledger.json").read_text())["t4_process_hours"]
    lines = [
        "# Craftax schedule-conditioned planner experiment",
        "",
        f"The primary window has ten events, `{PRIMARY}`. Its three dispatches follow three, three and one thought slots. Each thought segment starts from the latest 63 × 63 frame, pixel-derived wood count, reset plan, and previous executed action. An end token closes the segment early. A second consecutive action reuses the latest vector while the CNN reads the updated frame.",
        "",
        "## Generation check",
        "",
        "On native seed 3008, the original list prompt filled the 20-token cap with a numbered skeleton on both reset frames. Adding the count made generation stop at an end-of-utterance token on all five tested scenes. Raising the count-conditioned cap to 64 reproduced all five outputs exactly. The concrete prompt and literal copying control also failed to produce the recipe. Prompt tokens include a single chat start, the image block, the user-turn terminator and the assistant suffix. [Raw prompts, outputs and stop IDs](../../jobs/t4-14/results/raw.jsonl) · [Generation settings](../../jobs/t4-14/results/generation-config.json)",
        "",
        "## Training",
        "",
        f"{manifest['segments']} action segments from training seeds 2000–2015 include ordinary demonstrations, supplied wood, one wood before and after placement, and a real post-placement NOOP. Each example includes its current RGB and previous executed action. The short targets are “collect wood”, “place table” and “craft tool”. The list target contains the remaining recipe steps. Grounding uses stage instructions without directional labels. The first verb of each short target fits in one token. [Demonstration segments](segments.json) · [Training and evaluation code](../../schedule_adapter.py) · [CNN-only trajectories](cnn-episodes.json)",
        "",
        "Two independently initialized rank-8 LoRA adapters updated query and value projections in the last 12 language layers. The visual encoder, connector, rest of the backbone and original CNN remained frozen. Each fit used 480 balanced supervised updates. Short-text loss weights both the complete instruction and its dispatch prefix. Each arm received its own action projection, refitted from zero using CNN logits and both teacher and model-generated causal prefixes. Projection fitting gives extra weight to the state available at the scheduled action. The historical native-image projection and job 12 results are preserved.",
        "",
        f"The worker recorded {elapsed:.3f} T4 process-hours including setup, feature extraction, fitting and evaluation. [Worker ledger](../../jobs/"
        + result.parent.name
        + "/results/ledger.json)",
        "",
        "## Fresh decisions",
        "",
        "| Backbone and projection | CNN | h0 | h1 | h2 | h1 vs CNN corrected / spoiled | h2 vs h1 corrected / spoiled |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, rows in data.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    arm,
                    *[hit(rows, k) for k in range(4)],
                    edits(rows, 0, 2),
                    edits(rows, 2, 3),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Each entry uses the available prefix as denominator. EOS counts as a consumed token and later ungenerated prefixes are unavailable. The six decision groups contain eight maps each. Equivalent navigation moves use the same milestone criterion as the frozen checkpoint.",
        "",
        "| Group | CNN | Frozen h1 / h2 | Adapted 37 h0 | Adapted 37 h1 | Adapted 37 h2 | h2 corrected / spoiled | Adapted 91 h1 / h2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in sorted({r["group"] for r in data["frozen"]}):
        f, a, b = [[r for r in data[arm] if r["group"] == group] for arm in arms]
        lines.append(
            f"| {group} | {hit(a, 0)} | {hit(f, 2)} · {hit(f, 3)} | {hit(a, 1)} | {hit(a, 2)} | {hit(a, 3)} | {edits(a, 2, 3)} | {hit(b, 2)} · {hit(b, 3)} |"
        )
    lines += [
        "",
        "| Arm | Available h1 / h2 pairs | Median incremental h2 (ms) |",
        "|---|---:|---:|",
    ]
    for arm, rows in data.items():
        times = [1000 * r["prefix_s"][2] for r in rows if len(r["prefix_s"]) > 2]
        delay = f"{median(times):.1f}" if times else "—"
        lines.append(f"| {arm} | {len(times)} | {delay} |")
    lines += [
        "",
        "The incremental measurement reuses the current visual encoding and includes the language forward, greedy choice and hidden-state transfer.",
        "",
    ]
    lines += [
        "",
        "## Generated language",
        "",
        "| Arm | Exact remaining list | Exact short instruction | Correct first verb | Both zero / three stages | Both one-wood stages | Both one-wood stages with fixed recipe | Both before / post-NOOP with fixed recipe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, rows in data.items():
        maps = {(r["seed"], r["group"]): r for r in rows}

        def pair(first, second, field, maps=maps):
            return sum(
                all(
                    maps[seed, g][field] == SHORT[maps[seed, g]["stage"]]
                    for g in (first, second)
                )
                for seed in manifest["confirm"]
            )

        lists = sum(r["plan"] == "; ".join(STEPS[r["stage"] :]) for r in rows)
        short = sum(r["short"] == SHORT[r["stage"]] for r in rows)
        verb = sum(
            r["short"].split()[:1] == SHORT[r["stage"]].split()[:1] for r in rows
        )
        lines.append(
            f"| {arm} | {lists}/48 | {short}/48 | {verb}/48 | {pair('reset0', 'reset3', 'short')}/8 | {pair('before', 'post', 'short')}/8 | {pair('before', 'post', 'fixed_recipe_short')}/8 | {pair('before', 'post-noop', 'fixed_recipe_short')}/8 |"
        )
    lines += [
        "",
        "Full-text matching trims surrounding whitespace and requires the target wording. For the fixed-recipe before / post-NOOP pair, both frames have one wood, the same previous NOOP and the same high-level text. The scene supplies the distinguishing input.",
        "",
        "## Complete wooden-pickaxe episodes",
        "",
        "| Arm | Schedule | Reset list | Ordinary crafted | Supplied crafted | Median startup incl. first vision pass (s) | Later dispatch median / p95 / longest (ms) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    baseline = json.loads((DATA / "cnn-episodes.json").read_text())
    first = {(r["seed"], r["wood"]): r["events"][0]["rgb"] for r in baseline}
    for runs in episodes.values():
        assert all(r["events"][0]["rgb"] == first[r["seed"], r["wood"]] for r in runs)
    wood_success = [
        sum(r["success"] for r in baseline if r["wood"] == w) for w in (0, 3)
    ]
    lines.append(
        f"| CNN alone | A | — | {wood_success[0]}/4 | {wood_success[1]}/4 | — | — |"
    )
    for arm, rows in episodes.items():
        for schedule, source in sorted({(r["schedule"], r["source"]) for r in rows}):
            sample = [
                r
                for r in rows
                if (r["schedule"], r["source"], r["mode"])
                == (schedule, source, "serial")
            ]
            waits = [e["wait_s"] * 1000 for r in sample for e in r["events"][1:]]
            success = [
                sum(r["success"] for r in sample if r["wood"] == n) for n in (0, 3)
            ]
            line = f"| {arm} | {schedule} | {source} | {success[0]}/4 | {success[1]}/4 | {median(r['plan_s'] for r in sample):.3f} | "
            lines.append(
                line
                + " / ".join(f"{v:.1f}" for v in np.percentile(waits, [50, 95, 100]))
                + " |"
            )
    lines += [
        "",
        "Each schedule has the same 32-action cap on seeds 7200–7203. Later dispatch intervals include the preceding game step, observation and inference. Per-action timings and the first dispatch from reset are in the episode records. [Primary adapted replay from the first ordinary reset](ordinary-7200.gif)",
        "",
        "## Complete-episode CPU and T4 overlap",
        "",
        "| Seed | Start wood | Actions | Serial elapsed (s) | Overlap elapsed (s) | Serial / overlap longest later wait (ms) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    stages = read(DATA / "rollout-stages.jsonl")
    verb_lines = [
        "## Instructions at actual dispatch",
        "",
        "Fixed-frame decisions regenerate the high-level list at each probe. Full episodes keep the list written at reset. Each serial episode was reconstructed from its initial seed and executed moves; every before/after RGB hash was verified before scoring the first word of the available prefix against the teacher’s current stage.",
        "",
        "| Arm | Schedule | Reset list | Correct verb at dispatch | Collect / place / craft dispatches |",
        "|---|---|---|---:|---:|",
    ]
    for arm, schedule, source in sorted(
        {(r["arm"], r["schedule"], r["source"]) for r in stages}
    ):
        sample = [
            r
            for r in stages
            if (r["arm"], r["schedule"], r["source"]) == (arm, schedule, source)
        ]
        counts = [sum(r["stage"] == s for r in sample) for s in SHORT]
        verb_lines.append(
            f"| {arm} | {schedule} | {source} | {sum(r['correct_verb'] for r in sample)}/{len(sample)} | "
            + " / ".join(map(str, counts))
            + " |"
        )
    verb_lines += [
        "",
        "In both TAA and TTAA the primary adapted agent carried a placement instruction into all seven crafting moves. The CNN read the current image and crafted anyway. The ten-event schedule and TATA refreshed the thought for every move. Six additional frozen-TAA decisions on seed 7203 required returning to the table, a stage outside the three trained phrases. [Per-dispatch scoring and executed actions](rollout-stages.jsonl)",
        "",
    ]
    pos = lines.index("## Complete-episode CPU and T4 overlap")
    lines[pos:pos] = verb_lines
    times = []
    by_count = {}
    for r in episodes["adapted37"]:
        if r["mode"] != "overlap":
            continue
        serial = next(
            x
            for x in episodes["adapted37"]
            if (x["mode"], x["schedule"], x["source"], x["seed"], x["wood"])
            == ("serial", PRIMARY, "generated", r["seed"], r["wood"])
        )
        for a, b in zip(serial["events"], r["events"], strict=True):
            assert (a["rgb"], a["prefix"], a["action"], a["after"]) == (
                b["rgb"],
                b["prefix"],
                b["action"],
                b["after"],
            )
            by_count.setdefault(a["readout"], []).append(
                (a["wait_s"] * 1000, b["wait_s"] * 1000)
            )
        times.append(serial["total_s"] - r["total_s"])
        worst = [max(e["wait_s"] for e in x["events"][1:]) * 1000 for x in (serial, r)]
        lines.append(
            f"| {r['seed']} | {r['wood']} | {len(r['events'])} | {serial['total_s']:.3f} | {r['total_s']:.3f} | {worst[0]:.1f} / {worst[1]:.1f} |"
        )
    lines += [
        "",
        "| Pixel wood count at action | Paired dispatches | Serial median (ms) | Overlap median (ms) | Median paired saving (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for count, pairs in sorted(by_count.items()):
        a, b = np.array(pairs).T
        lines.append(
            f"| {count} | {len(a)} | {median(a):.1f} | {median(b):.1f} | {median(a - b):.1f} |"
        )
    checks = [
        e["readout"] == e["simulator_count"]
        for runs in episodes.values()
        for r in runs
        for e in r["events"]
    ]
    lines += [
        "",
        f"Median paired whole-episode time saved was {median(times):.3f} s across eight matched starts. The two modes alternated run order. The pixel inventory reader matched {sum(checks)}/{len(checks)} action-frame records, including repeated arms. The simulator label was used only for scoring.",
        "",
        "## Artifacts",
        "",
    ]
    primary = [
        r
        for r in episodes["adapted37"]
        if r["schedule"] == PRIMARY and r["source"] == "generated"
    ]
    totals = {
        mode: sum(r["total_s"] for r in primary if r["mode"] == mode)
        for mode in ("serial", "overlap")
    }
    longest = {
        mode: max(
            e["wait_s"] for r in primary if r["mode"] == mode for e in r["events"][1:]
        )
        for mode in totals
    }
    lines[-2:-2] = [
        f"The eight primary episodes totaled {totals['serial']:.2f} s serial and {totals['overlap']:.2f} s overlapped. The longest later action interval was {longest['serial']:.3f} s serial and {longest['overlap']:.3f} s overlapped. The first ordinary overlap episode had a long second dispatch interval. The trace does not isolate the source of that delay.",
        "",
    ]
    summary = []
    for arm in ("adapted37", "adapted91"):
        rows = data[arm]
        exact = sum(
            r["short"] == SHORT[r["stage"]]
            and r["plan"] == "; ".join(STEPS[r["stage"] :])
            for r in rows
        )
        available = [r for r in rows if len(r["correct"]) > 3]
        same = sum(r["correct"][1] == r["correct"][3] for r in available)
        summary.append(
            f"{arm} generated both the exact remaining list and the short instruction on {exact}/{len(rows)} fresh decisions. Correctness at h0 and h2 agreed on {same}/{len(available)} comparable frames."
        )
    runs = {
        (r["seed"], r["wood"], r["source"]): r
        for r in episodes["adapted37"]
        if r["schedule"] == PRIMARY and r["mode"] == "serial"
    }
    comparisons = []
    for seed, wood, source in runs:
        if source == "generated":
            gen, fixed = runs[seed, wood, source], runs[seed, wood, "fixed"]
            comparisons.append(
                [e["action"] for e in gen["events"]]
                == [e["action"] for e in fixed["events"]]
            )
    summary += [
        "",
        f"The primary generated-list and fixed-recipe agents executed identical action sequences on {sum(comparisons)}/{len(comparisons)} full episodes. [Ordinary-start replay](ordinary-7200.gif)",
        "",
    ]
    lines[2:2] = summary
    relative = Path("../../jobs") / result.parent.name / "results"
    for arm in arms:
        link = relative / arm
        lines.append(
            f"- **{arm}** [Decisions]({link}/decisions.jsonl) · [Episodes and per-action timings]({link}/episodes.jsonl) · [Action projection]({link}/projection.npy)"
            + (f" · [Language adapter]({link}/lora.pt)" if arm != "frozen" else "")
        )
    if intervention is not None:
        forced = read(intervention / "intervention.jsonl")
        repeat = read(intervention / "frozen91/decisions.jsonl")
        assert [
            (r["seed"], r["rgb"], r["previous"], r["allowed"]) for r in repeat
        ] == keys[0]
        lines += [
            "",
            "## Independent matched repeat",
            "",
            "| Training seed | Frozen h0 / h1 / h2 | Adapted h0 / h1 / h2 | h1 moves gained / lost after adaptation | h2 moves gained / lost |",
            "|---:|---|---|---:|---:|",
        ]
        for seed, f, a in (
            (37, data["frozen"], data["adapted37"]),
            (91, repeat, data["adapted91"]),
        ):
            change = []
            for k in (2, 3):
                diffs = [
                    int(y["correct"][k]) - int(x["correct"][k])
                    for x, y in zip(f, a, strict=True)
                    if min(len(x["correct"]), len(y["correct"])) > k
                ]
                change.append(f"{diffs.count(1)} / {diffs.count(-1)}")
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(seed),
                        " · ".join(hit(f, k) for k in (1, 2, 3)),
                        " · ".join(hit(a, k) for k in (1, 2, 3)),
                        *change,
                    ]
                )
                + " |"
            )
        frozen_ep = read(intervention / "frozen91/episodes.jsonl")
        lines += [
            "",
            f"The repeat frozen projection crafted on {sum(r['success'] for r in frozen_ep if r['wood'] == 0)}/4 ordinary starts and {sum(r['success'] for r in frozen_ep if r['wood'] == 3)}/4 supplied starts under the primary schedule.",
            "",
            "## Instruction substitution on fixed frames",
            "",
            "The primary adapted checkpoint was reloaded and reproduced all generated short IDs and moves on the 48 decisions. Each frame then received all three two-token instructions with the original plan and previous action. The simulator label identified the teacher-matched instruction for scoring. The other two interventions each contribute one outcome per frame.",
            "",
            "| Forced instruction | Frames × instructions | Correct at first token | Correct at second token |",
            "|---|---:|---:|---:|",
        ]
        for matched in (True, False):
            sample = [r for r in forced if r["matched"] == matched]
            lines.append(
                f"| {'Teacher-matched' if matched else 'Other two'} | {len(sample)} | {sum(r['correct'][1] for r in sample)}/{len(sample)} | {sum(r['correct'][2] for r in sample)}/{len(sample)} |"
            )
        groups = {}
        for r in forced:
            groups.setdefault((r["seed"], r["group"]), []).append(r)
        affected = [
            sum(len({r["actions"][k] for r in rr}) > 1 for rr in groups.values())
            for k in (1, 2)
        ]
        for k in (1, 2):
            deltas = []
            for rr in groups.values():
                matched = next(r for r in rr if r["matched"])
                deltas.extend(
                    int(matched["correct"][k]) - int(r["correct"][k])
                    for r in rr
                    if not r["matched"]
                )
            lines += [
                "",
                f"At token {k}, substituting the teacher-matched prefix for each alternative corrected {deltas.count(1)} and spoiled {deltas.count(-1)} of {len(deltas)} paired comparisons (two per frame).",
            ]
        startup = read(intervention / "startup.jsonl")
        extra = read(intervention / "native64.jsonl")
        original = {
            r["scene"]: r
            for r in read(DATA.parents[1] / "jobs/t4-14/results/raw.jsonl")
            if r["name"] == "native"
        }
        assert all(
            r["ids"][: len(original[r["scene"]]["ids"])] == original[r["scene"]]["ids"]
            for r in extra
        )
        link = Path("../../jobs") / intervention.parent.name / "results"
        lines += [
            "",
            f"Changing the forced text changed the predicted move on {affected[0]}/48 frames after one token and {affected[1]}/48 after two. This tests sensitivity to the specific instruction tokens with model parameters and scene held fixed. [Per-frame interventions]({link}/intervention.jsonl)",
            "",
            f"Across the 16 reset confirmation frames, median initial vision preparation took {median(r['vision_s'] for r in startup):.3f} s and median list decoding after vision preparation took {median(r['decode_s'] for r in startup):.3f} s. All decoded IDs matched the original adapted run. [Startup timings]({link}/startup.jsonl)",
            "",
            f"The frozen native prompt was also rerun at 64 tokens. On reset0 it returned {extra[0]['raw']!r} and on reset3 it returned {extra[1]['raw']!r}. [Untrimmed continuations]({link}/native64.jsonl)",
            "",
            f"[Repeat frozen decisions]({link}/frozen91/decisions.jsonl) · [Repeat frozen episodes]({link}/frozen91/episodes.jsonl) · [Repeat projection]({link}/frozen91/projection.npy)",
        ]
    (DATA / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
