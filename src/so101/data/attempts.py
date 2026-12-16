"""Offline-only attribution of attempts in the frozen 30 Hz BC replays."""
from dataclasses import dataclass

import numpy as np
import torch

from so101.evaluation.placement import misplacements, placement_flags, spans
from .demonstrations import phase_weights, sampling_weights
from .supervision import diagnostics


VARIANTS = ("D0", "D1", "D2", "D3", "D4")
PRE_ROLL = 15
RECOVERY_SHARE = .25
IMPORTANCE = {"normal": 1., "failed": .2, "correction": .5, "closure": 1.5,
              "placement": 1.5, "realign": 1.5}


def reopenings(targets, contact, end, threshold=15):
    """Close then reopen near contact before the useful grasp, in percentage points."""
    return [t for t in range(1, end)
            if targets[t] <= min(targets[t-1], targets[t+1])
            and contact[max(0, t-10):t+11].any()
            and min(targets[max(0, t-30):t+1].max(), targets[t:min(t+31, end+1)].max())
            - targets[t] >= threshold]


def losses(grasp, end):
    """Sustained grip followed by at least ten consecutive ungrasped frames."""
    return [(a, b) for a, b in spans(grasp[:end]) if b-a >= 3
            and any(j-i >= 10 for i, j in spans(~grasp[b:end]))]


def realignments(rows, contact, first_miss, placement, tolerance):
    """Find short, durable improvements after a misplaced touchdown.

    Compare post-command t to t-1. Require progress both relative to green
    and with green frozen, so pushing only the base cannot earn credit.
    """
    offset = np.array([r["center_offset_m"] for r in rows])
    red, green = (np.array([r["object_centers_m"][color][:2] for r in rows])
                  for color in ("red", "green"))
    # Include the action that breaks jaw contact. Stop at a gap or at centering.
    active = (contact | np.r_[False, contact[:-1]]) & np.r_[False, offset[:-1] > tolerance]
    active[:first_miss+1] = False
    active[placement+1:] = False
    worst_remaining = np.maximum.accumulate(offset[:placement+1][::-1])[::-1]
    useful = np.zeros(len(rows), dtype=bool)
    for a, b in spans(active):
        for t in range(a, b):
            end = min(t + 4, b - 1)  # one five-command execution window
            before = offset[t-1]
            if (before - offset[end] >= .001 and worst_remaining[end] < before
                    and before - np.linalg.norm(red[end] - green[t-1]) >= .001):
                useful[t:end+1] = True
    return useful


@dataclass
class Attempts:
    summary: dict
    phases: np.ndarray
    roles: np.ndarray
    recovery: np.ndarray

    @property
    def clean(self):
        return self.summary["clean"]

    def weights(self):
        return np.array([IMPORTANCE[role] for role in self.roles], dtype=np.float32)


def analyze(demo):
    """Derive retrospective labels. Frame t describes the result of command t."""
    meta, n = demo.metadata, len(demo.actions)
    rows = list(diagnostics(demo))
    if meta["config"]["control_hz"] != 30 or len(meta["phases"]) != n:
        raise ValueError(f"{demo.directory}: expected aligned 30 Hz BC phases")
    grasp = np.array([r["grasped"] for r in rows], dtype=bool)
    contact = np.array([bool(r["contact_jaws"]) for r in rows])
    old = np.asarray(meta["phases"])
    closure = np.flatnonzero(old == "closure")
    lift = meta["task"] == "lift"
    if lift:
        event = meta["crossing_step"] - 1
    else:
        substeps = meta["config"]["setup"]["scene"]["physics_hz"] // 30
        event = (meta["first_pickup_tick"] - 1) // substeps
    if not len(closure) or not 0 <= event < n or not grasp[event]:
        raise ValueError(f"{demo.directory}: missing verified grasp or milestone")
    # Use the final uninterrupted sample-level grasp leading to the verified event.
    # Lift height-only recordings need not contain a half-second pickup.
    useful = spans(grasp[:event+1])[-1][0]
    first = int(closure[-1])
    start = max(0, useful - PRE_ROLL)
    early = losses(grasp, useful)
    troughs = reopenings(demo.actions[:, -1], contact, useful)
    delayed = useful - first >= 30
    acquisition_retry = bool(early or troughs or delayed)
    phases = np.full(n, "approach", dtype="<U8")
    phases[start:useful+1] = "closure"
    phases[useful+1:] = "lift"
    roles = np.full(n, "normal", dtype="<U10")
    roles[start:useful+1] = "closure"
    recovery = np.zeros(n, dtype=bool)
    if acquisition_retry:
        failures = spans(grasp[:useful])
        failures += [(t, t+1) for t in troughs]
        # A sub-command contact can trigger first_grasp_tick without appearing
        # at a control boundary.
        if delayed:
            failures.append((first, first+1))
        last = max(b for _, b in failures)
        roles[max(0, min(a for a, _ in failures)-PRE_ROLL):start] = "correction"
        for a, b in failures:
            roles[max(0, a-PRE_ROLL):b] = "failed"
        recovery[last:event+1] = True

    placement = None
    off, off_released, carry_losses = [], [], []
    if lift:
        if meta["criterion"] == "hold":
            phases[event:] = "hold"
    else:
        tolerance = meta["config"].get("center_tolerance_m", .005)
        released = np.array([r["released"] for r in rows])
        supported = np.array([r["red_supported_by_green"] and r["green_supported_by_table"] for r in rows])
        good = supported & released & np.array([r["center_offset_m"] <= tolerance for r in rows])
        # A completed physical dwell also validates an off-center release.
        # Older archives can lack dwell fields and retain their original labels.
        if not good[-1] and rows[-1].get("stable_ticks", 0) >= rows[-1].get("required_ticks", np.inf):
            good = np.array([r.get("stable_ticks", 0) > 0 for r in rows]) & supported
        if not good[-1]:
            raise ValueError(f"{demo.directory}: missing final supported Stack placement")
        placement = spans(good)[-1][0]
        if placement <= event:
            raise ValueError(f"{demo.directory}: placement precedes pickup")
        after_pickup = np.arange(n) > event
        off, off_released = misplacements([placement_flags(r, tolerance) if event < t < placement else (False, False)
                                          for t, r in enumerate(rows)])
        # A deliberate release is not a loss unless a sustained regrasp follows.
        carry_losses = [(a, b) for a, b in spans(~grasp & after_pickup)
                        if b-a >= 10 and any(j-i >= 3 for i, j in spans(grasp[b:placement]))]
        retries = off + carry_losses
        last = max((b for _, b in retries), default=event+1)
        place_start = max(last, placement-PRE_ROLL)
        phases[event+1:place_start] = "carry"
        phases[place_start:] = "release"
        roles[place_start:] = "placement"
        if retries:
            # Penalize the approach into a miss and hands-off waiting. The
            # subsequent supported motion may already be a useful adjustment.
            failures = [(a, a+1) for a, _ in off] + off_released + carry_losses
            roles[max(event+1, min(a for a, _ in failures)-PRE_ROLL):place_start] = "correction"
            for a, b in failures:
                roles[max(event+1, a-PRE_ROLL):b] = "failed"
            recovery[last:] = True
        if off:
            aligned = realignments(rows, contact, off[0][0], placement, tolerance)
            for a, _ in off:
                aligned[a] = False
            for a, b in off_released:
                aligned[a:b] = False
            # Share the release sampling budget instead of making a brief
            # nudge a whole separate phase. Progress overrides failure pre-roll.
            phases[aligned] = "release"
            roles[aligned] = "realign"
            recovery[aligned] = True

    recovery[roles == "failed"] = False
    summary = dict(first_closure_end=first, successful_grasp_start=useful, lag_frames=useful-first,
                   event_frame=event, final_placement=placement, earlier_grasp_gap10=bool(early),
                   near_contact_reopen15=bool(troughs), delayed=delayed, off_center_release=bool(off_released),
                   off_center_support=bool(off), off_center_spans=off, off_center_release_spans=off_released,
                   realignment_spans=spans(roles == "realign"),
                   carry_regrasp=bool(carry_losses), clean=not (acquisition_retry or off or carry_losses),
                   recovery_spans=spans(recovery), failed_spans=spans(roles == "failed"),
                   correction_spans=spans(roles == "correction"))
    if not summary["clean"] and not recovery.any():
        raise ValueError(f"{demo.directory}: no successful recovery targets")
    return Attempts(summary, phases, roles, recovery)


def audit(demo, attempt, horizon=30):
    """Expected D0 sampling mass and loss mass, including all overlapping chunks."""
    n = len(demo.actions)
    first = np.flatnonzero(np.asarray(demo.metadata["phases"]) == "closure")
    useful = attempt.summary["successful_grasp_start"]
    final = np.arange(max(0, useful-PRE_ROLL), useful+1)
    weights = sampling_weights(demo, 0, False)
    mass = np.convolve(weights / np.minimum(horizon, n-np.arange(n)), np.ones(horizon))[:n]
    return dict(first_closure_weight=float(weights[first].sum()), successful_closure_weight=float(weights[final].sum()),
                weight_closure_without_success=float(weights[first[first+horizon <= useful]].sum()),
                first_window_loss_weight=float(mass[first].sum()), successful_window_loss_weight=float(mass[final].sum()))


def schedule(attempts, variant):
    """Separate start probabilities from weights on every target in a chunk."""
    if variant == "D0":
        return None, None
    if variant not in VARIANTS:
        raise ValueError(f"Unknown demonstration variant {variant}")
    starts, targets = [], []
    for a in attempts:
        weights = .5 + .5 * phase_weights(a.phases)
        if variant == "D2":
            importance = a.weights()
            weights *= importance
            targets.append(importance)
        elif variant in ("D3", "D4"):
            valid = np.ones(len(weights), bool) if a.clean else a.recovery & (variant == "D4")
            weights *= valid
            targets.append(valid.astype(np.float32))
        starts.append(weights)
    return torch.as_tensor(np.concatenate(starts)), targets or None


class AttemptBatches:
    """Keep the original group sizes and optimizer schedule, even on a subset."""
    def __init__(self, base, attempts, variant, starts, epochs, seed):
        self.base, self.generator = base, base.generator
        self.variant, self.epoch, self.seed = variant, 1, seed
        self.warmup = epochs // 2
        if variant in ("D1", "D2"):
            base.weights = starts
        if variant in ("D3", "D4"):
            self.episode = torch.from_numpy(np.repeat(np.arange(len(attempts)), np.diff(base.offsets)))
            clean = torch.tensor([a.clean for a in attempts])[self.episode]
            self.clean = starts * clean
            self.recovery = starts * ~clean
            if not self.clean.any() or (variant == "D4" and (not self.recovery.any() or not self.warmup)):
                raise ValueError("D3 needs clean demos and D4 also needs recoveries and at least two epochs")

    def draw(self, weights, count, group, rng):
        # Draw globally, then keep nearby batches within the five-video decoder cache.
        indices = torch.multinomial(weights, count, replacement=True, generator=rng)
        rank = torch.randperm(self.base.originals, generator=rng) // group
        return indices[torch.argsort(rank[self.episode[indices]], stable=True)]

    def __iter__(self):
        mix = self.variant == "D4" and self.epoch > self.warmup
        self.samples = dict(sim_starts=0, optimizer_steps=0)
        if self.variant in ("D3", "D4"):
            rng = torch.Generator().manual_seed(self.seed + 2000000 + self.epoch)
            total = self.base.offsets[-1]
            count = int(total * RECOVERY_SHARE) if mix else 0
            clean = self.draw(self.clean, total-count, 4, rng)
            corrected = self.draw(self.recovery, count, 1, rng) if count else None
            self.samples.update(clean_starts=0, recovery_starts=0)
            i = j = 0
        for batch in self.base:
            self.samples["sim_starts"] += len(batch)
            self.samples["optimizer_steps"] += 1
            if self.variant in ("D3", "D4"):
                k = int(self.samples["sim_starts"] * RECOVERY_SHARE) - j if mix else 0
                end = i + len(batch) - k
                indices = clean[i:end]
                if k:
                    indices = torch.cat((indices, corrected[j:j+k]))
                    indices = indices[torch.randperm(len(batch), generator=rng)]
                batch = indices.tolist()
                i, j = end, j+k
                self.samples.update(clean_starts=i, recovery_starts=j)
            yield batch
