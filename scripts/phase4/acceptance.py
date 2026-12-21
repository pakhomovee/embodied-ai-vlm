"""Generate a small, versionable decision record. Never bless inferred ground truth."""

import json

from scripts.phase4.extract import EV, OUT
from scripts.phase4.report import filehash
from scripts.phase4.tables import db


def run():
    report = json.loads((OUT / "report.json").read_text())

    def query(q):
        return db.sql(q.replace("@", OUT.as_posix())).fetchall()

    counts = query(
        """select count(distinct(task_id, episode)),count(distinct(task_id,episode,role_id)),count(distinct(task_id,episode,frame)),count(*) from '@/real_trajectories.parquet'"""
    )[0]
    assert counts == (250, 450, 67343, 125752)
    assert query("select count(*) from '@/simulation_ticks.parquet'")[0][0] == 2005732
    checks = {}
    for name, r in report.items():
        if "B3b_reserved" not in r:
            continue
        row = r["B3b_reserved"]
        n, total = row["coverage"]
        top = r["diagnostics"]["withheld_top"]
        wrist = r["diagnostics"]["withheld_wrist"]
        wlim = 25 if "left" in name else 12
        checks[name] = {
            "coverage": [n, total, n / total, n / total >= 0.8],
            "withheld_top_px": [top, top[1] <= 3 and top[2] <= 7],
            "withheld_wrist_px": [wrist, wrist[1] <= wlim],
            "opening_jitter_proxy_mm": r["diagnostics"]["opening_jitter_mm"],
            "conditional_episode_position_mm": row["phases"]["all"]["position_mm"],
            "conditional_transport_mm": row["phases"]["transport"]["position_mm"],
            "simulated_transfer_proxy": r["B3b_all"]["transfers"],
        }
    dynamics = json.loads((OUT / "synthetic-motion.json").read_text())
    result = {
        "counts": counts,
        "decision": "blocked"
        if not all(
            r[k][-1]
            for r in checks.values()
            for k in ("coverage", "withheld_top_px", "withheld_wrist_px")
        )
        else "requires independent verification",
        "unverified": [
            "absolute initial position",
            "real orientation",
            "independent three-frame event timing",
            "physical action mapping",
            "contact force",
            "real slip and drop recall",
        ],
        "gates": checks,
        "synthetic": dynamics,
        "plausibility": report["flags"],
        "outcomes": report["outcomes"],
        "tracking_mm": query(
            """select task_id,role_id,median(gripper_error_m)*1000,quantile_cont(gripper_error_m,.90)*1000 from '@/robot.parquet' where profile=1 group by all order by 1,2"""
        ),
        "provenance": filehash(OUT / "provenance.json"),
    }
    (EV / "phase4-scorecard.json").write_text(json.dumps(result, indent=2))
    print(result["decision"])


if __name__ == "__main__":
    run()
