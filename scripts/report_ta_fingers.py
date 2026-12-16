"""Pair a full finger audit with archived contact, camera and robustness measurements."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.report_ta_robustness import read_grid, write_table
from scripts.verify_ta_cameras import jaw_intervals, replay


def read(paths, *fields):
    records = {}
    for path in sorted(paths):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                key = (row["task"], int(row["episode"]), *(row[f] for f in fields))
                if key in records:
                    raise ValueError(f"Duplicate measurement {key}")
                records[key] = row
    return records


def timing(row):
    return all(row["jaw_" + end] and row["grip_" + end] and
               abs(int(row["jaw_" + end]) - int(row["grip_" + end])) <= 3
               for end in ("start", "end"))


def audit(folder, reference):
    results = read(folder.glob("*-outcome.csv"))
    labels = read([Path("experiments/records/ta-visual-labels.csv")])
    assert len(results) == 250 and results.keys() == labels.keys()
    for task in ("lift", "stack", "sort"):
        rows = [r for (t, i), r in results.items() if t == task]
        print(task, *(sum(int(r[field]) for r in rows) for field in ("expected", "passed")))
        for value in ("0", "1"):
            print("lost" if value == "0" else "gained",
                  [r["episode"] for r in rows if r["passed"] == value != r["expected"]])
    for field in ("expected", "passed"):
        print(field, Counter((labels[k]["visual_outcome"], r[field]) for k, r in results.items()))
    if next(iter(results.values()))["max_mm"]:
        print("Travel mm", min(float(r["min_mm"]) for r in results.values()),
              np.percentile([float(r["max_mm"]) for r in results.values()], [50, 90, 100]))
    before = read([reference / "contacts.csv"], "cube")
    after = read(folder.glob("*-contacts.csv"), "cube")
    assert len(before) == 350 and before.keys() == after.keys()
    for key in before:
        assert all(before[key][f] == after[key][f] for f in ("jaw_start", "jaw_end", "end_censored"))
    for task, cube in sorted({(t, c) for t, i, c in before}):
        keys = [k for k in before if k[0] == task and k[2] == cube]
        valid = [k for k in keys if before[k]["jaw_start"] and before[k]["end_censored"] == "0"]
        for d in (before, after):
            print(task, cube, "gripped", sum(bool(d[k]["grip_start"]) for k in keys),
                  "on time", sum(bool(timing(d[k])) for k in valid), "/", len(valid))
    old = read([reference / "metrics.csv"], "frame", "camera")
    new = read(folder.glob("*-images.csv"), "frame", "camera")
    assert len(old) == 5550 and old.keys() == new.keys()
    for t, v in sorted({(k[0], k[3]) for k in old}):
        keys = [k for k in old if k[0] == t and k[3] == v]
        print(t, v, len(keys), *(round(np.mean([float(d[k]["mae80"]) for k in keys]), 3)
                                  for d in (old, new)))
    # Image sampling predates the closing-direction check used for timing.
    data = replay.archive("sort")
    intervals = {}
    for i in range(100):
        state = np.stack(data["observation.state"][data["episode_index"] == i])
        intervals[i] = list(jaw_intervals(state))[-1] or (0, 0)
    for d in (old, new):
        rows = []
        for (t, i, f, camera), r in d.items():
            if camera != "left_wrist":
                continue
            a, b = intervals[i]
            real, sim = [np.array([float(r[f"green_{s}_{j}"]) for j in "uv"]) for s in ("real", "sim")]
            rows.append((i, int(f) == a+2, a > 0 and int(f) == (a+b)//2, np.linalg.norm(real-sim),
                         np.isfinite(real[0]) != np.isfinite(sim[0])))
        i, pickup, carry, error, mismatch = np.array(rows).T
        for mask in (i >= 0, i < 49, i >= 49, pickup > 0, carry > 0, i % 5 == 3):
            print(mask.sum(), np.round([*np.nanpercentile(error[mask], [50, 90]),
                                        100*mismatch[mask].mean()], 2))
    for name, records in (("outcomes", results), ("contacts", after), ("metrics", new)):
        write_table(folder / (name + ".csv"), list(records.values()))
    return results


def robustness(reference, candidate, outcomes):
    profiles = ("original", "refit")
    ids, base = read_grid(reference, profiles)
    new_ids, test = read_grid(candidate, profiles)
    assert ids == new_ids == list(range(100))
    for i in ids:
        for field, d in (("expected", base), ("passed", test)):
            assert outcomes["sort", i][field] == d[i, "refit", 0, 0]["success"]
    for p in profiles:
        for d in (base, test):
            groups = [[int(r["success"]) for (j, tag, x, y), r in d.items() if i == j and tag == p]
                      for i in ids]
            sensitive = [i for i in ids if d[i, p, 0, 0]["success"] == "1" and not all(groups[i])]
            if d is base:
                cohort = sensitive
            print(p, "all", sum(map(all, groups)), "sensitive", sensitive,
                  "baseline cohort pre-grip mm",
                  np.nanmedian([float(d[i, p, 0, 0]["pre_grip_mm"]) for i in cohort]))
            for size in (0, .5, 1, 2):
                rows = [r for k, r in d.items() if k[1] == p and float(r["radius_mm"]) == size]
                print(size, *(sum(int(r[field]) for r in rows)
                              for field in ("success", "red_placed", "green_placed")))
        print("shifted transitions", Counter((base[k]["success"], test[k]["success"])
                                             for k in base if k[1] == p and any(k[2:])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "reference", "baseline_grid", "candidate_grid"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    robustness(args.baseline_grid, args.candidate_grid, audit(args.audit, args.reference))
