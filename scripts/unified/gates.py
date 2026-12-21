"""Conservative decision gates. None means unavailable evidence."""


def evaluate(report):
    result = {}
    for name, limit in [
        ("lift-right", (10, 20)),
        ("stack-right", (8, 18)),
        ("sort-right", (10, 20)),
        ("sort-left", (15, 35)),
    ]:
        t, s = name.split("-")
        key = t + "/" + (s + "_wrist" if t == "sort" else "wrist") + "/all"
        q = report["centers"][key]
        med, p90, _ = q["errors"]
        obs = report["validation"][name]
        fingers = obs["unified"]["fingers"]
        xy = obs["unified"]["timing"]["0"]["xy"]
        test = report["fit"]["test"][name]
        result[name] = {
            "center": med[2] <= limit[0] and p90[2] <= limit[1],
            "regression": med[2] <= 1.05 * med[0] and p90[2] <= 1.05 * p90[0]
            if s == "right"
            else None,
            "detections": q["counts"][2] >= q["counts"][0],
            "anchors": obs["anchors"] >= 500 and obs["episodes"] >= 20,
            "pcb": test["board"][0] <= 5 and test["board"][1] <= 10,
            "xy": xy[1] <= 2 and xy[2] <= 4 if xy[0] else None,
            "fixed": fingers["fixed"][1] <= 3 and fingers["fixed"][2] <= 7,
            "moving": fingers["moving"][1] <= 5 and fingers["moving"][2] <= 12,
        }
        if s == "left":
            del result[name]["regression"]
    for name, x in report["reconstruction"]["unified"].items():
        if name == "synthetic":
            continue
        result[name] = {
            "visible": x["covered"][1] >= 0.8 * x["visible"],
            "withheld": x["wrist"][1] <= (20 if "left" in name else 12)
            and x["wrist"][2] <= (45 if "left" in name else 25),
        }
    result["synthetic"] = {
        k: v["position_mm"][0] <= 1 and v["position_mm"][1] <= 3
        for k, v in report["synthetic_motion"].items()
    }
    result["physics"] = {
        "unchanged": report["physics"]["peak"] == [0, 0]
        and report["physics"]["changed"] == 0
    }
    result["TA"] = {
        "range_transfer": None,
        "prior_excluded": report["TA"]["held_fold"]["median_capture"] <= 10,
    }
    return result
