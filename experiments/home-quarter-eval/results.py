"""Shared case identities and aggregation for fresh runs and score replay."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = json.loads((HERE / "reference.json").read_text())
PLAN = HERE / "plan.json"
if sha256(PLAN.read_bytes()).hexdigest() != REFERENCE["plan_sha256"]:
    raise ValueError("Development plan has changed")
SLOTS = json.loads(PLAN.read_text())["slots"]
if len(SLOTS) != 90 or len(REFERENCE["episodes"]) != len(SLOTS):
    raise ValueError("Expected all 90 development cases")


def summarize(records):
    """Use the official per-task denominators. Never score a partial run."""
    if set(records) != set(range(90)):
        raise ValueError("Incomplete evaluation")
    results = {}
    for task in ("lift", "stack"):
        cases = {i: s["case"] for i, s in enumerate(SLOTS) if s["case"]["task"] == task}
        for group, expected in (
            ("random", 40),
            ("native", 12),
            ("moderate", 20),
            ("strong", 8),
            ("fixed", 5),
        ):
            ids = [
                i
                for i, c in cases.items()
                if (
                    c["fixed"] >= 0
                    if group == "fixed"
                    else c["fixed"] < 0 and group in ("random", c["tier"])
                )
            ]
            if len(ids) != expected:
                raise ValueError(f"Bad cohort size for {task}/{group}")
            wins = sum(int(records[i]["ok"]) for i in ids)
            key = task + "/" + group
            results[key] = {"successes": wins, "episodes": expected}
            print(f"{key:16} {wins:2}/{expected:<2}  {100 * wins / expected:5.1f}%")
    return results
