"""Paired autonomous comparisons, with optional three-seed repeat summaries."""
import argparse
import json
from pathlib import Path
import statistics

from so101.trainer.runtime import write_json


def wilson(p, n):
    z = 1.96
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z * ((p*(1-p) + z*z/(4*n))/n)**.5 / (1 + z*z/n)
    return [max(0., center-radius), min(1., center+radius)]


def compare(paths, repeats=False):
    reports = [json.loads(p.read_text()) for p in paths]
    ref = reports[0]
    metrics = ["success", "pickup"]
    if ref["task"] == "lift" and all("height_success_rate_by_300" in r for r in reports):
        metrics.append("height")
    if ref["task"] == "stack" and all("relaxed_stack_rate" in r for r in reports):
        metrics.append("relaxed_stack")
    rows = []
    baseline = None
    for path, report in zip(paths, reports):
        if (report.get("handoff") or not report.get("seed_exclusions", {}).get("verified")
                or report["task"] != ref["task"] or report["environment"] != ref["environment"]):
            raise ValueError(f"{path}: expected verified autonomous reports on the same environment")
        trials = {r["seed"]: r for r in report["episodes"]}
        baseline = baseline or trials
        if trials.keys() != baseline.keys() or len(trials) != report["total"]:
            raise ValueError("Mismatched or duplicate evaluation seeds")
        item = {"path": str(path), "success": report["success_rate"], "wilson_95": report["wilson_95"],
                "pickup": report["pickup_rate_by_300"], "grasp": report["grasp_rate"],
                "pickup_wilson_95": wilson(report["pickup_rate_by_300"], len(trials)),
                "contact": report["contact_rate"], "execution": report.get("execution")}
        if "height" in metrics:
            item["height"] = report["height_success_rate_by_300"]
            item["height_wilson_95"] = wilson(item["height"], len(trials))
        if "relaxed_stack" in metrics:
            item["relaxed_stack"] = report["relaxed_stack_rate"]
            item["relaxed_stack_wilson_95"] = wilson(item["relaxed_stack"], len(trials))
        for key in metrics:
            def reached(trial):
                if key == "relaxed_stack":
                    return trial["relaxed_stack"]
                if key == "height":
                    return trial["height_success_by_300"]
                return trial["reason"] == "success" if key == "success" else trial["pickup_by_300"]
            diff = [int(reached(row)) - int(reached(baseline[seed])) for seed, row in trials.items()]
            item[key + "_paired"] = dict(gains=diff.count(1), losses=diff.count(-1),
                                         difference_pp=100 * statistics.mean(diff))
        rows.append(item)
    result = dict(task=ref["task"], episodes=ref["total"], runs=rows)
    if repeats:
        info = [json.loads((p.parent / "run.json").read_text()) for p in paths]
        for item, run in zip(rows, info):
            item["training_seed"] = run["seed"]
        manifests = [json.loads((p.parent / "dataset.json").read_text()) for p in paths]
        splits = [(m["episodes"], m.get("real")) for m in manifests]
        if (sorted(i["seed"] for i in info) != [42, 43, 44] or len(trials) != 100
                or any(i["training"] != info[0]["training"] for i in info)
                or any(s != splits[0] for s in splits)
                or any(r["execution"] != rows[0]["execution"] for r in rows)):
            raise ValueError("Expected matched repeats on 100 seeds with initialization seeds 42, 43 and 44")
        for key in metrics:
            scores = [r[key] for r in rows]
            result[key] = dict(mean=statistics.mean(scores), std=statistics.stdev(scores),
                               median=statistics.median(scores))
        result["pickup_gate"] = result["pickup"]["median"] >= .7
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--repeats", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.reports, args.repeats)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))
