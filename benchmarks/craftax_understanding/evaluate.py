"""Run an InternVL baseline, or score predictions from any model offline."""

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

TRACKS = ("perception", "visual_mechanics", "stated_mechanics")


def records(path):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        if obj["id"] in rows:
            raise ValueError(f"Duplicate ID in {path}")
        rows[obj["id"]] = obj
    return rows


def dataset(args, part):
    name = f"{args.split}.{part}.jsonl"
    path = args.dataset / name
    checksum = json.loads((args.dataset / "manifest.json").read_text())["sha256"][name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Changed dataset file: {name}")
    return records(path), checksum


def run(args):
    import requests

    from craftax_pilot.probe_format import parsed

    qs, checksum = dataset(args, "questions")
    previous = records(args.predictions)
    selected = {
        k: v for k, v in qs.items() if not args.track or v["track"] == args.track
    }
    meta_path = args.predictions.with_suffix(args.predictions.suffix + ".meta.json")
    model = requests.get(
        args.endpoint.removesuffix("/scene-probe") + "/health", timeout=10
    ).json()["model"]
    config = {
        "questions_sha256": checksum,
        "track": args.track,
        "model": model,
        "visual_stride": args.stride,
        "endpoint": args.endpoint,
    }
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != config:
            raise ValueError(
                "This output already belongs to a different configuration."
            )
    elif previous:
        raise ValueError("Missing run metadata for existing predictions.")
    else:
        meta_path.write_text(json.dumps(config, indent=2) + "\n")
    if previous.keys() - selected.keys():
        raise ValueError("Unknown ID in previous predictions")
    calls = 0
    with requests.Session() as session:
        for cid, q in selected.items():
            if cid in previous:
                continue
            content = [{"type": "text", "text": q["prompt"]}]
            if q["image"]:
                path = args.dataset / q["image"]
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != path.stem:
                    raise ValueError(f"Changed image: {path}")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + base64.b64encode(raw).decode()
                        },
                    }
                )
            start = time.monotonic()
            resp = session.post(
                args.endpoint,
                json={
                    "messages": [{"role": "user", "content": content}],
                    "visual_stride": args.stride,
                },
                timeout=180,
            )
            resp.raise_for_status()
            reply = resp.json()
            if reply["model"] != model:
                raise ValueError("Returned model changed")
            row = {
                "id": cid,
                "answer": parsed(reply),
                "raw": reply["answer"],
                "model": model,
                "seconds": round(time.monotonic() - start, 3),
                "completion_tokens": reply["completion_tokens"],
            }
            with args.predictions.open("a") as out:
                out.write(json.dumps(row) + "\n")
            calls += 1
            if calls % 12 == 0:
                print(f"{len(previous) + calls}/{len(selected)}", flush=True)
            if args.limit and calls >= args.limit:
                break


def matches(answer, k, expected):
    value = answer.get(k)
    if isinstance(value, str):
        value = re.sub(r"[ -]+", "_", value.strip().lower())
    return type(value) is type(expected) and value == expected


def frac(items):
    items = list(items)
    return {
        "correct": sum(items),
        "total": len(items),
        "accuracy": sum(items) / len(items) if items else None,
    }


def score(args):
    keys, _ = dataset(args, "key")
    if not args.predictions.exists():
        raise FileNotFoundError(args.predictions)
    preds = records(args.predictions)
    if preds.keys() - keys.keys():
        raise ValueError("Predictions contain IDs outside this split")
    results = {}
    details = []
    for track in TRACKS:
        if args.track and track != args.track:
            continue
        fields = {}
        domains = {}
        pairs = {}
        classes = {}
        mechanics = {}
        inventory = {}
        exact = []
        submitted = valid = 0
        for cid, key in keys.items():
            if key["track"] != track:
                continue
            ans = preds.get(cid, {}).get("answer")
            submitted += cid in preds
            if not isinstance(ans, dict):
                ans = {}
            expected = key["expected"]
            valid += all(type(ans.get(k)) is type(v) for k, v in expected.items())
            hits = []
            for field, value in expected.items():
                hit = matches(ans, field, value)
                hits.append(hit)
                fields.setdefault(field, []).append(hit)
                if track == "perception" and field in ("up", "right", "down", "left"):
                    classes.setdefault(value, []).append(hit)
                elif field == "count":
                    inventory.setdefault(
                        "empty" if value == 0 else "occupied", []
                    ).append(hit)
                elif track != "perception":
                    classes.setdefault(str(value).lower(), []).append(hit)
                details.append(
                    {
                        "id": cid,
                        "track": track,
                        "mechanic": key["mechanic"],
                        "pair": key["pair"],
                        "image": f"images/{key['scene']}.png",
                        "field": field,
                        "expected": value,
                        "predicted": ans.get(field),
                        "correct": hit,
                    }
                )
            exact.append(all(hits))
            domains.setdefault(key["domain"], []).append(all(hits))
            mechanics.setdefault(key["mechanic"], []).append(all(hits))
            pairs.setdefault(key["pair"], []).append(all(hits))
        results[track] = {
            "submitted": submitted,
            "valid": valid,
            "exact": frac(exact),
            "both_scenes_exact": frac(all(pair) for pair in pairs.values()),
            "by_field": {k: frac(v) for k, v in fields.items()},
            "by_class": {k: frac(v) for k, v in classes.items()},
            "macro_class_recall": sum(sum(v) / len(v) for v in classes.values())
            / len(classes),
            "by_mechanic": {k: frac(v) for k, v in mechanics.items()},
            "by_domain": {k: frac(v) for k, v in domains.items()},
        }
        if inventory:
            results[track]["count_by_occupancy"] = {
                k: frac(v) for k, v in inventory.items()
            }
    return results, details


def majority(args):
    """Trivial reference using the most frequent dev label for each field."""
    dev_args = argparse.Namespace(dataset=args.dataset, split="dev")
    dev, _ = dataset(dev_args, "key")
    counts = defaultdict(Counter)
    for row in dev.values():
        for k, v in row["expected"].items():
            counts[row["track"], k][v] += 1
    # Sorting makes ties reproducible even if the answer-key order changes.
    answers = defaultdict(dict)
    for (track, k), options in counts.items():
        answers[track][k] = min(
            options, key=lambda value: (-options[value], json.dumps(value))
        )
    qs, _ = dataset(args, "questions")
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("x") as out:
        for cid, q in qs.items():
            if args.track is None or args.track == q["track"]:
                out.write(json.dumps({"id": cid, "answer": answers[q["track"]]}) + "\n")


def scorecard(args, results, details):
    def ratio(metric):
        return f"{metric['correct']}/{metric['total']} ({metric['accuracy']:.1%})"

    lines = [
        f"# Craftax understanding v1 · {args.split}",
        "",
        "| Track | Submitted | Well-typed | Scene exact | Both scenes in a pair exact |",
        "|---|---:|---:|---:|---:|",
    ]
    for track, r in results.items():
        lines.append(
            f"| {track} | {r['submitted']} | {r['valid']} | {ratio(r['exact'])} | {ratio(r['both_scenes_exact'])} |"
        )
    p = results.get("perception")
    if p:
        lines.extend(
            [
                "",
                "## Perception",
                "",
                (
                    f"Facing direction: {ratio(p['by_field']['facing'])}. Exact inventory count: {ratio(p['by_field']['count'])}. "
                    f"Mean recall across observed neighboring block types: {p['macro_class_recall']:.1%}."
                ),
                "",
                "| Neighboring block | Correct placements |",
                "|---|---:|",
            ]
        )
        for name, metric in sorted(p["by_class"].items()):
            lines.append(f"| {name} | {ratio(metric)} |")
    tracks = [t for t in ("visual_mechanics", "stated_mechanics") if t in results]
    if tracks:
        lines.extend(
            [
                "",
                "## One-step outcomes",
                "",
                "| Mechanic | " + " | ".join(tracks) + " |",
                "|---" + "|---:" * len(tracks) + "|",
            ]
        )
        for name in sorted(results[tracks[0]]["by_mechanic"]):
            lines.append(
                "| "
                + name
                + " | "
                + " | ".join(ratio(results[t]["by_mechanic"][name]) for t in tracks)
                + " |"
            )
        if len(tracks) == 2:
            keys, _ = dataset(args, "key")
            by_scene = defaultdict(dict)
            for row in details:
                if row["field"] == "yes":
                    by_scene[keys[row["id"]]["scene"]][row["track"]] = row["correct"]
            counts = Counter(
                (v["visual_mechanics"], v["stated_mechanics"])
                for v in by_scene.values()
            )
            lines.extend(
                [
                    "",
                    (
                        "Across matched scenes, both conditions were correct on "
                        f"{counts[True, True]}, only the screenshot on {counts[True, False]}, only the stated facts on "
                        f"{counts[False, True]}, and neither on {counts[False, False]}."
                    ),
                ]
            )
    preds = records(args.predictions)
    selected = {r["id"] for r in details}
    if len(tracks) == 2:
        example = [
            r for r in details if r["mechanic"] == "table_cost" and r["field"] == "yes"
        ]
        pair = min(r["pair"] for r in example)
        lines.extend(
            [
                "",
                "## Example · placing a table",
                "",
                "These two screenshots differ only in wood count. The player faces sand in both.",
                "",
                "| Frame | Actual outcome | Screenshot answer | Stated-facts answer |",
                "|---|---|---|---|",
            ]
        )
        for qty, expected in [(1, False), (2, True)]:
            answer = {
                r["track"]: r
                for r in example
                if r["pair"] == pair and r["expected"] == expected
            }
            path = os.path.relpath(
                args.dataset / answer["visual_mechanics"]["image"],
                args.predictions.parent,
            )
            lines.append(
                f"| [{qty} wood]({path}) | {expected} | {answer['visual_mechanics']['predicted']} | {answer['stated_mechanics']['predicted']} |"
            )
    measured = [
        v
        for k, v in preds.items()
        if k in selected and isinstance(v.get("seconds"), (int, float))
    ]
    if measured:
        models = ", ".join(sorted({v["model"] for v in measured if v.get("model")}))
        lines.extend(
            [
                "",
                "## Run",
                "",
                (
                    f"{models}. {len(measured)} recorded requests, "
                    f"{sum(v['seconds'] for v in measured):.1f} seconds total client request time."
                ),
            ]
        )
    lines.extend(
        [
            "",
            (
                "Missing fields and missing submissions count as incorrect. "
                "A constant binary answer scores 50% per scene and 0% on matched pairs."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "score", "majority"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18766/scene-probe")
    parser.add_argument("--stride", type=float, choices=[1, 0.25], default=0.25)
    parser.add_argument(
        "--limit", type=int, help="Maximum new requests for this invocation"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.command == "run":
        import fcntl

        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
    elif args.command == "majority":
        majority(args)
    else:
        results, details = score(args)
        prefix = args.predictions.stem + ("-" + args.track if args.track else "")
        args.predictions.with_name(prefix + ".scores.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        with args.predictions.with_name(prefix + ".fields.csv").open(
            "w", newline=""
        ) as out:
            writer = csv.DictWriter(out, fieldnames=details[0].keys())
            writer.writeheader()
            writer.writerows(details)
        args.predictions.with_name(prefix + ".scores.md").write_text(
            scorecard(args, results, details)
        )
        for k, r in results.items():
            print(k, r["submitted"], "submitted,", r["exact"])


if __name__ == "__main__":
    main()
