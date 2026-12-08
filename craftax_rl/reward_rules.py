"""Run-level reward rules that can change while the run plays, without restarting anything.

A run directory may hold `reward_rules.py` with

    def rules(ctx):               # one round; returns {part name: value}
        parts = dict(ctx.parts)   # the built-in parts: reward (Craftax), penalty, shaping, invalid_penalty, ...
        parts["sapling"] = 0.05 if ctx.inventory_after["sapling"] > ctx.inventory_before["sapling"] else 0.0
        return parts
    LABELS = {"sapling": "found a sapling"}   # optional: how the model's reward line names new parts

The returned parts replace the built-in ones for that round: keep, change, drop or add parts. The round's RL reward is
their sum, and the model sees them in its next message like the built-in parts. The file is checked before every
round's reward, so a saved change applies to every round played after it; rounds already played keep their rewards.

Each round records the rules version (first 10 hex digits of the file's sha256; None = no file) in steps.jsonl and
in its block. Every version is copied to <run>/reward_rules/<version>.py and logged in
<run>/reward_rules/history.jsonl when first loaded. A version that fails to load is skipped (the last version that
loaded stays in effect); a round on which rules() raises uses the built-in parts. Both are logged once per version.

ctx fields: parts, step, action, valid, result, reward (Craftax), new_achievements, forced (thinking hit the cap),
thinking, answer, completion_tokens, stats_before/stats_after, inventory_before/inventory_after (dicts), achievements
(all unlocked so far), before/after (Craftax states), game (craftax_rl.env, for helpers such as no_effect).
"""
import hashlib
import importlib.util
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

FILE = "reward_rules.py"
PARTS = ("reward", "penalty", "shaping", "invalid_penalty", "no_effect_penalty")   # the built-in parts
_cache = {}   # run dir -> dict(stat, version, module, good, failed)


def scene_parts(target, newly_unlocked):
    """The only immediate RL reward for a prompted practice scene."""
    return {"scene_goal": float(target in newly_unlocked)}


def builtin_parts(profile, reward, before, after, forced, valid, idle):
    """The built-in parts of one round. `profile` is a models.Profile or its dict (meta.json "profile")."""
    from . import reward as shaping_mod
    get = profile.get if isinstance(profile, dict) else lambda k, d=None: getattr(profile, k, d)
    return dict(reward=float(reward), shaping=shaping_mod.shaping(before, after) if get("shaping") else 0.0,
                penalty=get("budget_penalty", 0.0) if forced else 0.0,
                invalid_penalty=get("invalid_penalty", 0.0) if not valid else 0.0,
                no_effect_penalty=get("no_effect_penalty", 0.0) if idle else 0.0)


def _log(run_dir, **row):
    d = run_dir / "reward_rules"
    d.mkdir(exist_ok=True)
    with open(d / "history.jsonl", "a") as f:
        f.write(json.dumps(dict(time=time.time(), **row)) + "\n")
    print(f"reward rules {row.get('version')}: {row.get('event')}" + (f": {row['error']}" if row.get("error") else ""),
          flush=True)


_modules = {}  # version -> module


def _exec(path, version):
    if version not in _modules:
        spec = importlib.util.spec_from_file_location(f"reward_rules_{version}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not callable(getattr(module, "rules", None)):
            raise TypeError(f"{path} must define rules(ctx)")
        module.version = version
        _modules[version] = module
    return _modules[version]


def version_of(source):
    return hashlib.sha256(source).hexdigest()[:10]


def load_file(path):
    """Rules from any file (e.g. to re-score old trajectories); its version is its hash."""
    path = Path(path)
    return _exec(path, version_of(path.read_bytes()))


def load_version(run_dir, version):
    """A version recorded by a run (its copy in <run>/reward_rules/), or None if there is no copy."""
    path = Path(run_dir) / "reward_rules" / f"{version}.py"
    return _exec(path, version) if path.exists() else None


def run(module, parts, ctx):
    """Apply one rules module to one round: (parts, labels). Raises what rules() raises."""
    ctx = dict(ctx)
    target = ctx.pop("scene_target", None)
    out = module.rules(SimpleNamespace(parts=dict(parts), **ctx))
    if target in ctx.get("new_achievements", []) and "achievement_depth" in out:
        other = dict(ctx, new_achievements=[a for a in ctx["new_achievements"] if a != target])
        without_target = module.rules(SimpleNamespace(parts=dict(parts), **other))
        out["achievement_depth"] = without_target.get("achievement_depth", 0.0)
    return {str(k): float(v) for k, v in out.items()}, getattr(module, "LABELS", {})


def _load(run_dir, path, entry):
    source = path.read_bytes()
    version = version_of(source)
    if version == entry.get("version"):
        return
    entry["version"] = version
    copy = run_dir / "reward_rules" / f"{version}.py"
    copy.parent.mkdir(exist_ok=True)
    if not copy.exists():
        copy.write_bytes(source)
    try:
        module = _exec(copy, version)
    except Exception as exc:
        entry["module"] = None
        _log(run_dir, version=version, event="failed to load; using the last working rules",
             error=f"{type(exc).__name__}: {exc}", fallback=entry.get("good") and entry["good"].version)
        return
    entry["module"] = entry["good"] = module
    _log(run_dir, version=version, event="loaded")


def current(run_dir):
    """The rules module in effect for `run_dir` (re-read if the file changed), or None."""
    run_dir = Path(run_dir)
    path = run_dir / FILE
    entry = _cache.setdefault(run_dir, {"failed": set()})
    try:
        st = path.stat()
    except FileNotFoundError:
        if entry.get("version") is not None:
            _log(run_dir, version=None, event="file removed; built-in rewards")
        entry.update(version=None, module=None, good=None, stat=None)
        return None
    if entry.get("stat") != (st.st_mtime_ns, st.st_size):
        entry["stat"] = (st.st_mtime_ns, st.st_size)
        _load(run_dir, path, entry)
    return entry.get("module") or entry.get("good")


def apply(run_dir, parts, **ctx):
    """(parts to use, rules version, labels) for one round. `parts` are the built-in parts; `ctx` the round's facts."""
    module = current(run_dir)
    if module is None:
        return parts, None, {}
    try:
        out, labels = run(module, parts, ctx)
        return out, module.version, labels
    except Exception as exc:
        entry = _cache[Path(run_dir)]
        if module.version not in entry["failed"]:
            entry["failed"].add(module.version)
            _log(Path(run_dir), version=module.version, event="raised on a round; built-in parts used for it",
                 error=traceback.format_exception_only(type(exc), exc)[-1].strip())
        return parts, None, {}
