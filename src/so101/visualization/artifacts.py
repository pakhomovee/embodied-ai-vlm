"""Read the shareable subset of training, evaluation and diagnostic artifacts."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile


VALIDATION = re.compile(r"validation-(\d+)\.json")
METRICS = ("train_nll", "validation_nll", "train_l1", "validation_l1", "copy_l1",
           "real_validation_l1", "real_validation_copy_l1", "real_validation_issued_mae",
           "real_starts", "sim_starts", "clean_starts", "recovery_starts", "segment_starts", "optimizer_steps",
           "validation_issued_mae", "train_objective", "validation_objective", "train_aux_front",
           "train_aux_wrist", "train_aux_grasp", "train_aux_alignment",
           "clip_rate", "grip_gap_pp", "grip_losses", "stalled", "jitter", "train_kl",
           "train_latent_variance", "train_reconstruction", "validation_reconstruction",
           "grip_approach", "grip_closure", "grip_lift", "grip_carry", "grip_release", "grip_hold",
           "arm_approach", "arm_closure", "arm_lift", "arm_carry", "arm_release", "arm_hold",
           "reward", "loss", "kl", "collection_steps_s", "transitions")
EPISODE_METRICS = ("steps", "first_motion_s", "first_contact_s", "first_grasp_s", "first_pickup_s",
                   "first_crossing_s", "bottom_height_m", "longest_hold_s", "peak_red_height_m",
                   "center_offset_m", "min_carry_offset_m", "stable_s", "longest_stable_s",
                   "pre_pickup_green_displacement_m", "clip_rate", "jitter", "grip_gap_pp",
                   "grip_losses", "handoff_step")
FLAGS = ("pickup_by_225", "pickup_by_300", "height_success_by_300", "stalled", "supported",
         "supported_release", "lost_before_support", "off_center_support", "off_center_release", "relaxed_stack")
STANDALONE = {"development.json": "development", "development-pickup.json": "pickup_development",
              "confirmation.json": "confirmation", "test.json": "test"}


def number(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def counts(values):
    if not isinstance(values, dict):
        return {}
    return {key: value for key, value in values.items() if type(value) is int and value >= 0}


def read_object(path, warnings):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        warnings.append(f"{path.parent.name}/{path.name} could not be read.")
        return {}


def read_metrics(path, warnings):
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError):
        warnings.append(f"{path.parent.name}/{path.name} could not be read.")
        return []
    rows = []
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            stage = "ppo" if "update" in row else "bc"
            step = row.get("update" if stage == "ppo" else "epoch")
            if type(step) is not int or step < 1:
                raise ValueError("invalid step")
        except ValueError:
            if index != len(lines) or line.endswith("\n"):
                warnings.append(f"{path.parent.name}/{path.name} line {index} was skipped.")
            continue
        rows.append((stage, step, {**{key: number(row.get(key)) for key in METRICS},
                                    "outcomes": counts(row.get("outcomes"))}))
    return rows


def protocol_id(environment):
    if not environment or not isinstance(environment, dict):
        return None
    canonical = json.dumps(environment, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def report(path, warnings, task, environment=None, *, value=None, allow_handoff=False):
    if value is None:
        value = read_object(path, warnings)
    if not value:
        return None
    if (value.get("handoff") or value.get("autonomous") is False) and not allow_handoff:
        warnings.append(f"{path.parent.name}/{path.name} is an expert handoff diagnostic.")
        return None
    if value.get("task", task) != task:
        warnings.append(f"{path.parent.name}/{path.name} belongs to another task.")
        return None
    total, successes = value.get("total"), value.get("successes")
    if type(total) is not int or type(successes) is not int or not 0 <= successes <= total or total < 1:
        warnings.append(f"{path.parent.name}/{path.name} has invalid trial counts.")
        return None
    raw_episodes = value.get("episodes")
    episodes = []
    if isinstance(raw_episodes, list):
        for row in raw_episodes:
            if not isinstance(row, dict) or type(row.get("seed")) not in (str, int):
                continue
            episodes.append({
                "seed": str(row["seed"]), "reason": str(row.get("reason") or "unknown"),
                **{key: number(row.get(key)) for key in EPISODE_METRICS},
                **{key: row[key] for key in FLAGS if isinstance(row.get(key), bool)},
                "hold_interruptions": counts(row.get("hold_interruptions")),
            })
    bounds = value.get("wilson_95")
    interval = None
    if isinstance(bounds, list) and len(bounds) == 2:
        lo, hi = map(number, bounds)
        if lo is not None and hi is not None and 0 <= lo <= successes / total <= hi <= 1:
            interval = [lo, hi]
    settings = value.get("environment", environment)
    if not isinstance(settings, dict):
        settings = {}
    execution = value.get("execution") or {}
    if not isinstance(execution, dict):
        execution = {}
    exclusion = value.get("seed_exclusions")
    verified = isinstance(exclusion, dict) and exclusion.get("verified") is True
    execution = {k: execution[k] for k in ("execute", "temporal_ensemble", "ensemble_coefficient", "horizon")
                 if k in execution and (isinstance(execution[k], bool) or number(execution[k]) is not None)}
    return {"successes": successes, "total": total, "rate": successes / total, "interval": interval,
            "verified": verified, "execution": execution, "handoff": value.get("handoff"),
            "device": (value.get("runtime") or {}).get("device") if isinstance(value.get("runtime"), dict) else None,
            "checkpoint_sha256": value.get("checkpoint_sha256"),
            **{key: number(value.get(key)) for key in (
                "latency_ms_p50", "latency_ms_p95", "jitter", "grip_losses", "stalled",
                "pickup_given_grasp", "hold_given_height", "placement_given_pickup",
                "off_center_episodes", "off_center_releases", "successes_after_off_center", "success_given_off_center",
                "retention_given_pickup", "supported_release_rate", "relaxed_stack_rate", "mean_hold_s", "mean_stable_s")},
            "height_rate": number(value.get("height_success_rate_by_300")),
            "any_pickup_rate": number(value.get("pickup_rate")),
            "pickup_rate": number(value.get("pickup_rate_by_300")),
            "early_pickup": number(value.get("pickup_rate_by_225")),
            "clip_rate": number(value.get("clip_rate")), "gap": number(value.get("grip_gap_pp")),
            "grasp_rate": number(value.get("grasp_rate")), "contact_rate": number(value.get("contact_rate")),
            "protocol": protocol_id(settings),
            "checkpoint": checkpoint_name(value.get("checkpoint")),
            "thresholds": {key: number(settings.get(key)) for key in
                           ("hold_s", "dwell_s", "center_tolerance_m")},
            "episodes": episodes}


def best_validation(directory, warnings, stage, options, validations, metrics):
    """Prefer the trainer's saved decision. Reconstruct older runs using the same tie-break."""
    chunk = stage == "bc" and options.get("architecture") in ("chunk", "act")
    loss_key = "validation_l1" if chunk else "validation_nll"
    if stage == "bc":
        saved = read_object(directory / "best.json", warnings)
        if saved and type(saved.get("epoch")) is int and number(saved.get("value")) is not None:
            return {"step": saved["epoch"], "metric": saved.get("metric"), "value": saved["value"],
                    **({"checkpoint": checkpoint_name(saved["checkpoint"])} if "checkpoint" in saved else {})}
        if options.get("evaluation_episodes") == 0:
            losses = [(row[loss_key], step) for step, row in metrics.items() if row[loss_key] is not None]
            if not losses:
                return None
            loss, step = min(losses)
            return {"step": step, "metric": loss_key, "value": loss}
    pickup = stage == "bc" and options.get("pickup_only")
    field = "pickup_rate" if pickup else "rate"
    candidates = [row for row in validations if row[field] is not None]
    if not candidates:
        return None

    def score(row):
        loss = metrics.get(row["step"], {}).get(loss_key)
        tie = ()
        if chunk:
            names = (["pickup_rate"] if not pickup else []) + ["grasp_rate", "contact_rate"]
            tie = tuple(row[k] if row[k] is not None else -math.inf for k in names)
        return (row[field], *tie, -loss if stage == "bc" and loss is not None else -math.inf)

    best = max(candidates, key=score)
    return {"step": best["step"], "metric": "pickup_rate_by_300" if pickup else "success_rate",
            "value": best[field]}


def load_run(directory, run_id, warnings):
    run = read_object(directory / "run.json", warnings)
    task = run.get("task")
    if task not in ("lift", "stack"):
        warnings.append(f"{directory.name} is waiting for a Lift or Stack run.json.")
        return None
    rows = read_metrics(directory / "metrics.jsonl", warnings)
    args = run.get("arguments")
    checkpoint = args.get("bc_checkpoint") if isinstance(args, dict) else None
    stage = run.get("stage")
    if stage not in ("bc", "ppo"):
        stage = rows[0][0] if rows else "ppo" if checkpoint else "bc"
    latest = {step: row for row_stage, step, row in rows if row_stage == stage}
    environment = run.get("environment") or {}
    validations = []
    for path in directory.glob("validation-*.json"):
        match = VALIDATION.fullmatch(path.name)
        if match and (result := report(path, warnings, task, environment)) is not None:
            validations.append({"step": int(match[1]), **result})
    validations.sort(key=lambda result: result["step"])
    manifest = read_object(directory / "dataset.json", warnings)
    dataset = manifest.get("episodes")
    split = Counter(row.get("split") for row in dataset if isinstance(row, dict)
                    and row.get("split") in ("train", "validation")
                    and row.get("used_steps", row.get("pickup_prefix_steps", 1))) if isinstance(dataset, list) else {}
    stages = run.get("training")
    options = stages.get(stage) if isinstance(stages, dict) else None
    if not isinstance(options, dict):
        options = {}
    chunk = stages.get("chunk", {}) if isinstance(stages, dict) else {}
    if not isinstance(chunk, dict):
        chunk = {}
    selections = {}
    for role in ("task", "pickup", "study"):
        chosen = read_object(directory / f"best_{role}.json", warnings)
        if type(chosen.get("epoch")) is int:
            selections[role] = chosen["epoch"]
    study = manifest.get("demonstrations")
    if isinstance(study, dict) and study.get("variant") in ("D0", "D1", "D2", "D3", "D4"):
        split = dict(split, demo_variant=study["variant"], clean_train=number(study.get("clean_train")),
                     warmup_epochs=number(study.get("warmup_epochs")))
    if isinstance(study, dict) and study.get("variant") in ("D5", "D6", "D7"):
        split = dict(split, demo_variant=study["variant"],
                     removed_steps=number((manifest.get("placement") or {}).get("removed")),
                     added_segments=sum("file" in r for r in (manifest.get("segments") or {}).get("candidates", [])))
    real = manifest.get("real")
    if isinstance(real, dict) and isinstance(real.get("episodes"), list):
        split = dict(split, real_fraction=number(real.get("fraction")))
        for part in ("train", "validation"):
            rows = [r for r in real["episodes"] if isinstance(r, dict) and r.get("split") == part]
            split["real_" + part] = len(rows)
            for key in ("eligible", "full", "supervised_offsets"):
                split[f"real_{part}_{key}"] = sum(number(r.get(key)) or 0 for r in rows)
    return {
        "id": run_id, "name": directory.name, "task": task, "stage": stage,
        "seed": run.get("seed"), "device": run.get("device"),
        "commit": run.get("commit"), "config_sha256": run.get("config_sha256"),
        "architecture": options.get("architecture"), "split_seed": options.get("split_seed"),
        "conditioning": "full" if chunk.get("previous_command") else chunk.get("command_conditioning", "none"),
        "representation": chunk.get("action_representation", "absolute"),
        "selected_epochs": selections,
        "budget": number(options.get("updates" if stage == "ppo" else "epochs")),
        "target_kl": number(options.get("target_kl")), "dataset": dict(split),
        "best": best_validation(directory, warnings, stage, options, validations, latest),
        "metrics": [{"step": step, **latest[step]} for step in sorted(latest)],
        "validation": validations,
        **{key: report(directory / name, warnings, task) for name, key in STANDALONE.items()},
    }


def checkpoint_name(value):
    if not isinstance(value, str):
        return None
    return Path(value).name if value.startswith("/") else value


def evaluation_rows(data):
    """Use one row format for training checkpoints and independent evaluator jobs."""
    for run in data["runs"]:
        origin = {"run_id": run["id"], "name": run["name"], "task": run["task"], "stage": run["stage"],
                  "training_seed": run["seed"]}
        for row in run["validation"]:
            yield {**origin, "group": "validation", **row, "device": row["device"] or run["device"]}
        for key in STANDALONE.values():
            if row := run[key]:
                checkpoint = row.get("checkpoint") or ""
                role = {"best_pickup.pt": "pickup", "best_task.pt": "task"}.get(checkpoint)
                chosen = run["selected_epochs"].get(role)
                if run["best"] and checkpoint in ("best.pt", run["best"].get("checkpoint")):
                    chosen = run["best"]["step"]
                yield {**origin, "group": key, **row, "selected_epoch": chosen,
                       "device": row["device"] or run["device"]}
    yield from data["standalone"]


def portable(data):
    """Flatten the evaluation index for the browser and archive. Store each trial only once."""
    excluded = {"validation", *STANDALONE.values()}
    return {**{k: v for k, v in data.items() if k != "standalone"},
            "runs": [{k: v for k, v in run.items() if k not in excluded} for run in data["runs"]],
            "evaluations": list(evaluation_rows(data))}


def read_snapshot(path):
    """Read only the portable JSON. Never extract files or reuse the supplied HTML."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            files = [f for f in archive.infolist() if Path(f.filename).name == "results.json"]
            if len(files) != 1 or files[0].file_size > 256 * 1024**2:
                raise ValueError("Expected one results.json of at most 256 MiB")
            value = json.loads(archive.read(files[0]))
    else:
        value = json.loads(path.read_bytes())
    if (not isinstance(value, dict) or value.get("version") != 2
            or not isinstance(value.get("runs"), list) or not isinstance(value.get("evaluations"), list)):
        raise ValueError("Expected an SO-101 version 2 results export")
    # Keep the exported IDs. The browser joins the flat evaluation table to each run by ID.
    result = {}
    for key in ("runs", "evaluations", "offline", "swaps", "checks", "replays", "history", "paired"):
        rows = value.get(key, [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid {key} table")
        result[key] = rows
    for run in result["runs"]:
        if (not all(k in run for k in ("id", "task", "name", "stage", "seed", "device"))
                or not isinstance(run.get("metrics"), list)):
            raise ValueError("Incomplete run record")
        run.update(validation=[], **dict.fromkeys(STANDALONE.values()))
    for report in result["evaluations"]:
        if not all(k in report for k in ("task", "group", "total", "name", "episodes")):
            raise ValueError("Incomplete evaluation record")
    result["standalone"] = result.pop("evaluations")
    result["warnings"] = [str(w) for w in value.get("warnings", [])]
    return result


def discover(inputs):
    """One level covers study/run and study/baseline. Never traverse trace or video trees."""
    seen = set()
    for path in inputs:
        path = Path(path).resolve()
        paths = [path]
        if path.is_dir() and not (path / "run.json").exists():
            for child in sorted(path.iterdir()):
                if child.is_symlink() or not child.is_dir() or child.name in ("traces", "videos"):
                    continue
                if any(child.glob("*.json")):
                    paths.append(child)
        for item in paths:
            if item not in seen:
                seen.add(item)
                yield item


def offline_rows(value, task, name, epoch):
    """Keep scalar errors and per-joint arrays without the training environment."""
    for split in ("train", "validation", "real_train", "real_validation"):
        split_data = value.get(split, {})
        if not isinstance(split_data, dict):
            continue
        for group, horizons in split_data.get("groups", {}).items():
            for horizon, metrics in horizons.items():
                if not str(horizon).isdigit() or not isinstance(metrics, dict):
                    continue
                row = dict(task=task, name=name, epoch=epoch, split=split, group=group, horizon=int(horizon))
                for key in ("starts", "steps", "clip_rate", "direction_accuracy"):
                    row[key] = number(metrics.get(key))
                for key in ("raw_mae", "limited_mae", "copy_mae", "measured_mae", "clip_amount_mae"):
                    values = metrics.get(key)
                    if isinstance(values, list) and len(values) == 6:
                        row[key] = list(map(number, values))
                yield row


def add_artifact(data, path, task_hint=None):
    """Classify the public metrics in a report. Ignore arbitrary JSON, jobs and paths."""
    warnings = data["warnings"]
    value = read_object(path, warnings)
    if not value:
        return
    name = path.parent.name
    task = value.get("task") or task_hint
    if not task:
        # Early replay and preflight files only encode the task in their names.
        task = next((t for t in ("lift", "stack") if t in path.stem.split("-") or name.startswith(t + "-")), None)
    if task not in ("lift", "stack"):
        return
    stem = path.stem
    if "runs" in value and "episodes" in value:
        # compare_bc.py can store absolute report paths. Retain the identifiers only.
        for item in value["runs"]:
            report_path = Path(item["path"])
            for metric in ("pickup", "success", "height"):
                pair = item.get(metric + "_paired")
                if not pair:
                    continue
                data["paired"].append(dict(task=task, comparison=stem, metric=metric,
                    reference="/".join(Path(value["runs"][0]["path"]).parts[-2:]),
                    report="/".join(report_path.parts[-2:]), episodes=number(value["episodes"]),
                    **{k: number(pair.get(k)) for k in ("gains", "losses", "difference_pp")}))
    elif "initial" in value and "final" in value and "passed" in value:
        data["checks"].append(dict(task=task, name=name, passed=value["passed"] is True,
                                   initial=number(value["initial"]), final=number(value["final"])))
    elif "train" in value and "validation" in value:
        match = re.fullmatch(r"offline-(\d+)", stem)
        epoch = int(match[1]) if match else None
        data["offline"].extend(offline_rows(value, task, name, epoch))
        for split in ("train", "validation", "real_train", "real_validation"):
            for phase, row in value.get(split, {}).get("swap_l1", {}).items():
                data["swaps"].append(dict(task=task, name=name, epoch=epoch, split=split, phase=phase,
                    **{k: number(row.get(k)) for k in ("episodes", "original", "front", "wrist", "command")}))
    elif "physics" in value and "episodes" in value:
        for row in value["episodes"]:
            data["replays"].append(dict(task=task, name=name, mode=stem, seed=str(row["seed"]),
                steps=number(row.get("steps")), physics=value["physics"] is True,
                first_difference=counts(row["first_difference"]),
                max_abs={key: number(v) for key, v in row.get("max_abs", {}).items()}))
    elif "historical_disagreements" in value:
        for metric, seeds in value["historical_disagreements"].items():
            data["history"].append(dict(task=task, name=name, metric=metric, seeds=list(map(str, seeds))))
    elif "total" in value and "successes" in value:
        record = report(path, warnings, task, value=value, allow_handoff=True)
        if not record:
            return
        group = STANDALONE.get(path.name, "evaluation")
        if record["handoff"] or value.get("autonomous") is False:
            group = "handoff-" + str(record["handoff"] or "other")
        elif stem == "diagnose" or stem.endswith("-traces"):
            group = "diagnose"
        elif stem.startswith("execution-") or re.fullmatch(r"(lift|stack)-(1|3|5|ensemble)", stem):
            group = "execution"
        label = f"{name} / {stem}" if group == "evaluation" else name
        data["standalone"].append(dict(task=task, name=label, group=group, **record))


def load_progress(directories):
    data = {"version": 2, "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runs": [], "standalone": [], "offline": [], "swaps": [], "checks": [], "replays": [],
            "history": [], "paired": [], "warnings": []}
    seen = set()
    paths = list(discover(directories))
    runs = {path for path in paths if (path / "run.json").is_file()}
    snapshots = set()
    for path in paths:
        task = None
        # A study may contain an old export alongside actively changing raw runs.
        # Prefer those raw runs, and only auto-open a snapshot in an extracted folder.
        if (path.is_dir() and (path / "results.json").is_file()
                and not any(p == path or p.parent == path for p in runs)):
            path = path / "results.json"
        if path.is_file() and (path.suffix.lower() == ".zip" or path.name == "results.json"):
            try:
                tables = read_snapshot(path)
                fingerprint = hashlib.sha256(json.dumps(tables, sort_keys=True, allow_nan=False).encode()).digest()
                if fingerprint not in snapshots:
                    snapshots.add(fingerprint)
                    for key, rows in tables.items():
                        data[key].extend(rows)
            except (OSError, ValueError, BadZipFile, RuntimeError, TypeError) as err:
                data["warnings"].append(f"Cannot open {path.name}. {err}")
            continue
        if path.is_file():
            # A run already reads these reports with their checkpoint metadata.
            if path.parent in runs and (path.name in STANDALONE or VALIDATION.fullmatch(path.name)):
                continue
            files = [path]
        elif path.is_dir():
            training = path in runs
            if training:
                run_id = hashlib.sha256(str(path).encode()).hexdigest()[:16]
                run = load_run(path, run_id, data["warnings"])
                if run:
                    task = run["task"]
                    data["runs"].append(run)
            files = [f for f in sorted(path.glob("*.json"))
                     if not f.name.endswith(".job.json") and
                     f.stem not in ("run", "dataset", "best", "best_task", "best_pickup", "best_offline",
                                    "results", "frozen") and not (training and
                     (f.name in STANDALONE or VALIDATION.fullmatch(f.name)))]
        else:
            data["warnings"].append(f"Waiting for {path.name}.")
            continue
        for file in files:
            if file in seen:
                continue
            seen.add(file)
            try:
                add_artifact(data, file, task)
            except (TypeError, KeyError, ValueError, AttributeError):
                data["warnings"].append(f"{file.parent.name}/{file.name} has an invalid report format.")
    data["warnings"] = list(dict.fromkeys(data["warnings"]))
    return data
