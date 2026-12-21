"""Frozen benchmark summaries. Episode-block uncertainty and explicitly conditional estimates."""

import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from importlib.metadata import version

import numpy as np

from scripts.phase4.benchmark import LABEL, db, dist, summary, table
from scripts.phase4.extract import EV, OUT, ROOT
from scripts.phase4.reconstruct import DATA
from scripts.phase4.validate import DEST


def records(name):
    with (OUT / f"{name}.jsonl").open() as f:
        return [json.loads(line) for line in f]


def ci(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    samples = np.random.default_rng(42).choice(values, (2000, len(values)))
    return np.percentile(np.median(samples, 1), [2.5, 97.5]).round(3).tolist()


def fraction(x):
    n = len(x)
    if not n:
        return [0, 0, None, None]
    p = sum(x) / n
    z = 1.96
    d = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        int(sum(x)),
        n,
        *np.round(
            100 * (p + z * z / (2 * n) + np.array([-d, d])) / (1 + z * z / n), 2
        ).tolist(),
    ]


def filehash(f):
    h = hashlib.sha256()
    with f.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest():
    files = []
    for base in (
        "dataset/lerobot-v3/real",
        "configs",
        "src/so101/simulator",
        "src/so101/actuator",
        "scripts/phase4",
    ):
        files.extend(
            p
            for p in (ROOT / base).rglob("*")
            if p.suffix in (".mp4", ".parquet", ".json", ".yaml", ".py")
            and (
                not base.startswith("dataset")
                or p.relative_to(ROOT / base).parts[0] in ("lift", "stack", "sort")
            )
        )
    files += [
        ROOT / "scripts/replay_ta_fixed.py",
        EV / "ta-visual-labels.csv",
        EV / "ta-jaw-events.csv",
        EV / "ta-refined-replays.csv",
        EV / "camera-diagnostic/demo-motion.json",
    ]
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "system": platform.platform(),
                "python": sys.version,
                "versions": {k: version(k) for k in ("numpy", "duckdb", "sapien")},
                "seed": 9000000,
                "files": {str(p.relative_to(ROOT)): filehash(p) for p in sorted(files)},
            },
            indent=2,
        )
    )


def run():
    data = records("physics_metrics")
    outcomes = records("outcomes")
    perturb = records("perturbations")
    events = defaultdict(list)
    for r in records("interaction_events"):
        events[
            r["task"], r["episode"], r["side"], r["role"], r["mode"], r["event"]
        ].append(r)
    result = {}
    pairs = []
    for t, s, role in [
        ("lift", "right", "red"),
        ("stack", "right", "red"),
        ("stack", "right", "green"),
        ("sort", "right", "red"),
        ("sort", "left", "green"),
    ]:
        group = [r for r in data if (r["task"], r["side"], r["role"]) == (t, s, role)]
        name = f"{t}-{s}-{role}"
        info = result[name] = {}
        observations = defaultdict(list)
        for r in group:
            if r["phase"] != "all" or r["mode"] != "B3b" or r["split"] != "reserved":
                continue
            i = r["episode"]
            raw = np.load(DATA / f"{t}-{i}.npz")[role]
            end = (
                int(LABEL[t, i]["review_frame"]) + 1
                if int(LABEL[t, i]["pre_intervention"])
                else len(raw)
            )
            x = raw[:end]
            wrist = 2 if t == "sort" and s == "right" else 1
            with np.load(DEST / f"{t}-{i}.npz") as f:
                for k in f.files:
                    if not k.startswith(role + "_"):
                        continue
                    label = k[len(role) + 1 :]
                    vals = f[k][:end]
                    if label.startswith("omit"):
                        j = int(label[-1])
                        if j in (0, wrist):
                            observations[
                                "withheld_" + ("top" if not j else "wrist")
                            ].extend(vals[:, j + 1])
                    else:
                        observations[label + "_wrist"].extend(vals[:, wrist + 1])
                        observations[label + "_shift_mm"].extend(vals[:, 0])
            ok = x[:10, 7] < 2
            if ok.sum() >= 4:
                p = x[:10, :3][ok]
                observations["opening_jitter_mm"].extend(
                    1000 * dist(p - np.median(p, axis=0))
                )
        info["diagnostics"] = {k: summary(v) for k, v in observations.items()}
        for mode in ("B3a", "B3b", "C_proxy"):
            for partition in ("all", "reserved"):
                pool = [
                    r
                    for r in group
                    if r["mode"] == mode
                    and r["phase"] == "all"
                    and (partition == "all" or r["split"] == partition)
                ]
                coverage = [sum(r[k] for r in pool) for k in ("covered", "visible")]
                phases = {}
                for phase in (
                    "all",
                    "before_contact",
                    "interaction",
                    "pregrasp",
                    "transport",
                    "final",
                ):
                    rows = [
                        r
                        for r in group
                        if r["mode"] == mode
                        and r["phase"] == phase
                        and (partition == "all" or r["split"] == partition)
                    ]
                    phases[phase] = {}
                    for key in (
                        "position_mm",
                        "angle_deg",
                        "height_mm",
                        "relative_mm",
                        "slip_change_mm",
                        "displacement_mm",
                        "tool_mm",
                        "jaw_pp",
                    ):
                        vals = [r[key] for r in rows if r[key] != None]
                        phases[phase][key] = {
                            "stats": summary(vals),
                            "median_ci": ci(vals),
                        }
                timing = {}
                for ev in (
                    "first_contact",
                    "pre_grasp_displacement",
                    "grasp",
                    "liftoff",
                    "transport",
                    "slip",
                    "rotation",
                    "release",
                    "impact",
                    "settling",
                    "drop",
                    "retry",
                ):
                    diffs = []
                    observed = 0
                    extra = 0
                    for r in pool:
                        key = t, r["episode"], s, role
                        truth = events[(*key, "real", ev)]
                        predictions = list(events[(*key, mode, ev)])
                        if ev == "first_contact":
                            truth = truth[:1]
                            predictions = predictions[:1]
                        for item in truth:
                            observed += 1

                            def error(p, item=item):
                                return max(
                                    item["lower"] - p["start"],
                                    p["start"] - item["upper"],
                                    0,
                                )

                            if predictions:
                                hit = min(predictions, key=error)
                                predictions.remove(hit)
                                diff = error(hit)
                                diffs.append(diff)
                            else:
                                diff = None
                            if partition == "all":
                                pairs.append(
                                    {
                                        "task": t,
                                        "episode": key[1],
                                        "role": role,
                                        "side": s,
                                        "mode": mode,
                                        "event": ev,
                                        "lower": item["lower"],
                                        "upper": item["upper"],
                                        "error_frames": diff,
                                        "within_three": diff != None and diff <= 3,
                                    }
                                )
                        extra += len(predictions)
                    timing[ev] = {
                        "candidates": observed,
                        "unmatched": observed - len(diffs),
                        "additional": extra,
                        "within_three": sum(d <= 3 for d in diffs),
                        "errors": summary(diffs),
                    }
                info[mode + "_" + partition] = {
                    "coverage": coverage,
                    "phases": phases,
                    "timing": timing,
                    "causes": Counter(r["hypothesis"] for r in pool),
                    "transfers": fraction(
                        [
                            r["sim_transport"]
                            for r in pool
                            if LABEL[t, r["episode"]]["visual_outcome"]
                            == "likely_success"
                        ]
                    ),
                }
        print(
            name,
            info["B3b_reserved"]["coverage"],
            info["diagnostics"]["withheld_top"],
            info["diagnostics"]["withheld_wrist"],
            flush=True,
        )
    table("event_matches", pairs)
    result["outcomes"] = {}
    for task in ("lift", "stack", "sort"):
        for mode in ("B3a", "B3b", "C_proxy"):
            group = [r for r in outcomes if r["task"] == task and r["mode"] == mode]
            result["outcomes"][task + "_" + mode] = {
                label: fraction(
                    [
                        r["terminal"] == "success"
                        for r in group
                        if label in ("all", r["label"])
                    ]
                )
                for label in (
                    "all",
                    "likely_success",
                    "failure",
                    "ambiguous",
                    "incomplete",
                )
            }
        for r in [x for x in perturb if x["task"] == task]:
            r["kind"] = (
                r["variant"].split("_")[1]
                if r["variant"].startswith(("red", "green"))
                else r["variant"].split("_")[0]
            )
        for kind in ("x", "y", "yaw", "jaw", "repeat"):
            group = [x for x in perturb if x["task"] == task and x["kind"] == kind]
            unique = {(x["episode"], x["variant"]): x["changed"] for x in group}
            result["outcomes"][task + "_" + kind] = {
                "flips": sum(unique.values()),
                "runs": len(unique),
                "peak_mm": summary([x["peak_mm"] for x in group]),
                "grip_changes": sum(x["grip_changed"] for x in group),
            }
    result["flags"] = db.sql(
        f"""select task_id,episode,profile,role_id,min(tick),max(tick),flags from '{OUT}/simulation_ticks.parquet' where flags<>0 group by all"""
    ).fetchall()
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    manifest()


if __name__ == "__main__":
    run()
