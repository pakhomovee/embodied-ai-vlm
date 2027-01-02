"""Check physical transmission through a row against the saved episode."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from audit_contact import check_slide
from evidence import dumps, sha256
from params import EpisodeParams
from scoring import TABLE_BIT


def examine(z, episode, op):
    p = EpisodeParams.loads(str(z["params"]))
    group = op["row_bodies"]
    payload = op["held"]
    chain = [payload, *group]
    cells = op["row_slots"]
    if len(set(chain)) != len(chain) or len(group) < 2 or len(group) != len(cells):
        raise ValueError("row identity")
    cols = [p.cells[k][0] for k in cells]
    if (
        any(p.cells[k][1] for k in cells)
        or not np.all(np.diff(cols) == np.diff(cols)[0])
        or abs(cols[0] - cols[1]) != 1
    ):
        raise ValueError("noncontiguous row")
    a, b = op["start"], op["stop"]
    contact = check_slide(z, op)
    raw = z["ticks"][8 * a : 8 * b]
    contacts = z["lateral_contacts"]
    c = contacts[(contacts["tick"] > 8 * a) & (contacts["tick"] <= 8 * b)]
    links = []
    for i, j in zip(chain, group):
        events = c[(c["a"] == min(i, j)) & (c["b"] == max(i, j))]
        links.append(
            dict(
                bodies=(i, j),
                samples=len(events),
                peak_N=240.0 * float(np.max(events["impulse"], initial=0.0)),
                impulse_Ns=float(events["impulse"].sum()),
            )
        )
    pts = z["poses"][a : b + 1, group, :3].astype(float) * 1000
    grid = p.sites()[cells]
    axis = np.asarray(op["axis"])
    shift = (pts - pts[:1])[:, :, :2]
    travel = shift[-1] @ axis
    cross = float(np.max(abs(shift @ np.array([-axis[1], axis[0]]))))
    start = np.linalg.norm((pts[0] - grid)[:, :2], axis=1)
    end = np.linalg.norm((pts[-1] - grid)[:, :2], axis=1)
    tick_clear = not np.any(raw["hit"] & sum(1 << i for i in group))
    supported = bool(np.all(raw["on"][:, group] & TABLE_BIT))
    # The next check must retain each original member, in the same row,
    # and show the incoming gripped body in the adjacent site.
    post = next((x for x in episode["checks"] if x["t"] >= b), None)
    slot = p.cells.index((2 * cols[0] - cols[1], 0)) if (2 * cols[0] - cols[1], 0) in p.cells else -1
    checked = bool(
        post
        and slot >= 0
        and post["k"] == slot
        and all(
            post["ids"][k] == body and not post["issue"][k] for k, body in zip([slot, *cells], chain)
        )
    )
    verified = bool(
        contact["confirmed"]
        and supported
        and tick_clear
        and all(link["samples"] > 0 for link in links)
        and min(travel) > 0.45
        and np.max(start) - np.max(end) > 0.5
        and cross <= 1.65
    )
    return dict(
        index=episode["idx"],
        seed=episode["case"]["seed"],
        start=a,
        stop=b,
        sequence=chain,
        slots=cells,
        axis=axis,
        travel_mm=travel,
        original_mm=start,
        after_mm=end,
        contact=contact,
        links=links,
        arm_clear=tick_clear,
        table=supported,
        cross_mm=cross,
        first_check=checked,
        verified_motion=verified,
        passed=episode["passed"],
        verified_build=verified and checked and episode["passed"],
    )


def review(name):
    folder = Path(os.environ["WALL_RUN"]) / "panel" / name
    table = []
    for r in map(json.loads, (folder / "results.jsonl").read_text().splitlines()):
        selected = [op for op in r.get("slides", []) if op.get("mechanism") == "held row"]
        if not selected:
            continue
        path = folder / r["trace"]
        if sha256(path) != r["sha256"]:
            raise ValueError("trace hash")
        with np.load(path, allow_pickle=False) as z:
            table.extend(examine(z, r, op) for op in selected)
    (folder / "row-proof.jsonl").write_text("".join(dumps(t) + "\n" for t in table))
    print(
        name,
        len(table),
        "motions",
        sum(t["verified_motion"] for t in table),
        "verified deliveries in passing walls",
        sum(t["verified_build"] for t in table),
    )
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    review(cli.parse_args().name)
