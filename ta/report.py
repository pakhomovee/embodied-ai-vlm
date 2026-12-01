"""Aggregate actual episode logs by model, split and base map. Keep individual fit seeds separate."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def table(dest, name, rows):
    if rows:
        with (dest / name).open("w") as f:
            w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
            w.writeheader()
            w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    summary = []
    outcomes = []
    diagnostics = []
    profiles = []
    entries = defaultdict(dict)
    for root in a.runs:
        for path in sorted(root.rglob("run.json")):
            conf = json.loads(path.read_text())
            if "weights" not in conf:
                continue
            tag = str(path.parent)
            data = [
                json.loads(f.read_text())
                for f in sorted(path.parent.glob("*.json"))
                if f != path
            ]
            data = [r for r in data if r.get("eligible", True)]
            if not data:
                continue
            state = Path(conf["state"])
            manifest = conf.get("fit") or json.loads(
                (state.parent / "manifest.json").read_text()
            )
            c = manifest["config"]
            method = c["arm"] + ("-pre" if conf["pre"] == "True" else "")
            group = (
                c["seed"],
                conf["split"],
                conf["family"],
                conf["plan"],
                bool(c["tiny"]),
                c.get("memory", 0),
                c["data"],
                conf.get("cap"),
            )
            for variant in sorted({r.get("variant", "offline") for r in data}):
                subset = [r for r in data if r.get("variant", "offline") == variant]
                events = [e for r in subset for e in r["events"]]
                keys = dict(
                    run=tag,
                    method=method,
                    seed=c["seed"],
                    variant=variant,
                    split=conf["split"],
                    tiny=c["tiny"],
                )
                diagnostics.append(
                    dict(
                        **keys,
                        decisions=len(events),
                        pre_correct=sum(e["correct_pre"] for e in events),
                        post_correct=sum(e["correct_post"] for e in events),
                        gained=sum(
                            e["correct_post"] and not e["correct_pre"] for e in events
                        ),
                        lost=sum(
                            e["correct_pre"] and not e["correct_post"] for e in events
                        ),
                    )
                )
                if conf["mode"] == "offline":
                    continue
                for r in subset:
                    target = (
                        "MAKE_STONE_PICKAXE"
                        if conf["family"] == "S4"
                        else "MAKE_WOOD_PICKAXE"
                    )
                    first = r["first"].get(target, float("inf"))
                    row = dict(
                        **keys,
                        id=r["id"],
                        map=r["seed"],
                        steps=len(r["events"]),
                        wall_seen=r["wall_seen"],
                        entered=r["entered"],
                        retreated=r["retreated"],
                        recovered=r["recovered"],
                        teacher_len=len(r["teacher_route"]),
                        seconds=r["seconds"],
                        death=r["death"],
                        timeout=r["timeout"],
                        blocked=sum(e["blocked"] for e in r["events"]),
                        repeat_do=sum(
                            e["ineffective_do"] and prev["ineffective_do"]
                            for prev, e in zip(r["events"], r["events"][1:])
                        ),
                        success=r["success"],
                        **{f"by{cap}": first <= cap for cap in (32, 64, 128, 256)},
                        **r["first"],
                    )
                    outcomes.append(row)
                    entries[(group, variant)][method, r["seed"]] = r["success"]
                summary.append(
                    dict(
                        **keys,
                        maps=len(subset),
                        success=sum(r["success"] for r in subset),
                        recovery=sum(r["recovered"] for r in subset),
                        deaths=sum(r["death"] for r in subset),
                    )
                )
                ts = [e["timing"] for r in subset for e in r["events"][1:]]
                series = {
                    k: [t[k] for t in ts if k in t]
                    for k in sorted({k for t in ts for k in t})
                }
                series["interval"] = [
                    e["interval"] for r in subset for e in r["events"][1:]
                ]
                series["startup"] = [r["startup"] for r in subset]
                series["episode"] = [r["seconds"] for r in subset]
                for label, vals in series.items():
                    if vals:
                        profiles.append(
                            dict(
                                **keys,
                                component=label,
                                n=len(vals),
                                median=np.median(vals),
                                p95=np.percentile(vals, 95),
                                maximum=max(vals),
                            )
                        )
    paired = []
    for (group, variant), results in entries.items():
        for left, right in (("A", "B"), ("B", "C"), ("C-pre", "C")):
            maps = sorted(
                {m for method, m in results if method == left and (right, m) in results}
            )
            if not maps:
                continue
            d = np.array([int(results[right, m]) - int(results[left, m]) for m in maps])
            boot = np.random.default_rng(2026).choice(d, (4000, len(d))).mean(1)
            paired.append(
                dict(
                    seed=group[0],
                    split=group[1],
                    family=group[2],
                    plan=group[3],
                    tiny=group[4],
                    variant=variant,
                    left=left,
                    right=right,
                    maps=len(maps),
                    delta=d.mean(),
                    low=np.percentile(boot, 2.5),
                    high=np.percentile(boot, 97.5),
                )
            )
    for name, rows in [
        ("native.csv", summary),
        ("episodes.csv", outcomes),
        ("fixed-state.csv", diagnostics),
        ("timing.csv", profiles),
        ("paired.csv", paired),
    ]:
        table(a.out, name, rows)


if __name__ == "__main__":
    main()
