"""Join returned reset decisions to the exact native frames and summarize CPU controls."""

import json
from collections import Counter

from .decision_audit import OUT, ROOT, save
from .tasks import STAGES


def main():
    metrics = ROOT / "metrics"
    read = lambda f: json.loads(f.read_text())
    rows = read(OUT / "dev/cases.json")
    completed = read(metrics / "partial-plan/completed.json")
    reset = {}
    for r in rows:
        if r["group"] not in ("reset0", "reset3"):
            continue
        run = next(
            e
            for e in completed
            if e["seed"] == r["seed"]
            and e["task"] == 0
            and e["paired"] == bool(r["wood"])
        )
        first = run["turns"][0]
        assert first["frame_sha256"] == r["rgb_sha256"]
        reset[r["seed"], r["wood"]] = first["subgoal"]
    summary = {}
    for split, seeds in [
        ("replication", range(3000, 3008)),
        ("development", range(3008, 3020)),
    ]:
        summary[split] = {
            "n": len(seeds),
            "stage_pairs": sum(reset[s, 0] == 0 and reset[s, 3] == 1 for s in seeds),
            "native_stage_predictions": Counter(
                STAGES[reset[s, w]] for s in seeds for w in (0, 3)
            ),
            "always_zero": {"zero": len(seeds), "three": 0, "pairs": 0},
        }
    save(OUT / "native-stage.json", summary)
    swaps = read(OUT / "dev/swap.json")
    prior = read(metrics / "previous-action-check.json")
    for r in swaps:
        for state, field in [("place", "with_place"), ("noop", "with_noop")]:
            p = max(range(6), key=r[state].__getitem__)
            hist = next(
                x for x in prior if x["seed"] == r["seed"] and x["teacher"] == 2
            )
            assert p == hist[field]
    save(
        OUT / "seed-manifest.json",
        {
            "reset": "split(key(seed)) then env.reset(second key); replace only inventory.wood",
            "historical": list(range(3000, 3008)),
            "selection": list(range(3008, 3020)),
            "format_confirmation": list(range(6400, 6408)),
            "token_development": list(range(3000, 3020)),
            "token_confirmation": list(range(6500, 6508)),
            "moving": list(range(3008, 3016)),
            "goal": "wooden pickaxe",
            "token_input": "native 63x63",
            "official_final_used": False,
            "exclusions": 0,
            "group_counts": Counter(r["group"] for r in rows),
            "stage_counts": Counter(r["stage_text"] for r in rows),
            "cpu_correct": Counter(r["group"] for r in rows if r["cnn_correct"]),
            "selection_order": ["native", "enlarged", "full_with_hud", "native16"],
            "selection_score": "complete stage pairs; first maximum wins",
            "tie_scores": "first argmax in supplied order",
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
