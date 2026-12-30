"""Phase-aware selection of student decision boundaries for DAgger."""

import itertools

import numpy as np

STRIDE = 5
BUDGET = 20
CANDIDATE_BUDGET = BUDGET + 8
SAMPLER_VERSION = 3
RECOVERY_PRIORITY = 8

# Goals per arm. A decision covers every phase in its executed prefix.
# Prioritize short events and corrections before repeated coverage of long phases.
QUOTAS = {
    "lift": {"close": 2, "descend": 3, "lift": 4, "hold": 3},
    "stack": {
        "release": 2,
        "close": 2,
        "lower": 3,
        "carry": 2,
        "raise": 1,
        "retreat": 1,
        "descend": 1,
    },
    "sort": {
        "release": 1,
        "close": 1,
        "lower": 1,
        "carry": 1,
        "raise": 1,
        "retreat": 1,
        "descend": 1,
    },
}
TEMPORAL_BINS = {"lift": 8, "stack": 6, "sort": 4}
ARMS = {"lift": ("right",), "stack": ("right",), "sort": ("left", "right")}


def recovery_kind(before, after):
    """Identify a corrective transition, excluding normal release, retreat and parking."""
    if not before or not after or before == after:
        return ""
    retry = after in {"clear", "approach", "descend"}
    if before == "close" and retry:
        return "miss"
    if before in {"lift", "hold", "raise", "carry", "lower"}:
        if retry:
            return "drop"
        if after == "close":
            # The jaws can still have contact while rebuilding pressure.
            return "reclose"
    if before in {"release", "retreat", "done"} and (retry or after == "close"):
        return "regrasp"
    if (
        (before == "descend" and after in {"clear", "approach"})
        or (before == "carry" and after == "raise")
        or (before == "lower" and after in {"raise", "carry"})
        or (before in {"release", "retreat"} and after in {"raise", "carry", "lower"})
    ):
        return "realign"
    return ""


def recovery_signals(student, windows):
    """[decision, arm] tags from the student path and separate teacher branches.

    The student trace contains expert recommendations at each visited state.
    A reversal between replans belongs to the next actionable decision. Do not
    concatenate competing teacher futures into a fictitious trajectory.
    """
    n, stride, arms = windows.shape
    if (
        student.ndim != 2
        or student.shape[1] != arms
        or not (n - 1) * stride < len(student) <= n * stride
    ):
        raise ValueError("Student trace does not match decision windows")
    tags = np.full((n, arms), "", dtype="<U8")
    for a in range(arms):
        for t in range(1, len(student)):
            kind = recovery_kind(student[t - 1, a], student[t, a])
            if kind:
                i = (t + stride - 1) // stride
                # A terminal reversal without a later query has no student
                # recovery state. Never backdate it to a pre-failure decision.
                if i < n and (not tags[i, a] or tags[i, a] in ("realign", "reclose")):
                    tags[i, a] = kind
        for i, block in enumerate(windows[:, :, a]):
            for before, after in itertools.pairwise(block):
                kind = recovery_kind(before, after)
                if kind and (not tags[i, a] or tags[i, a] in ("realign", "reclose")):
                    tags[i, a] = kind
    return tags


def validate_budget(limit):
    if limit is not None and (
        not isinstance(limit, (int, np.integer)) or limit < BUDGET
    ):
        raise ValueError(
            f"Expected at least {BUDGET} candidates or None for exhaustive replay"
        )


def shortlist(student, seed, task, limit=CANDIDATE_BUDGET):
    """Use recommendations along the live student path only to assign replay work."""
    validate_budget(limit)
    n = (len(student) + STRIDE - 1) // STRIDE
    if limit is None or n <= limit:
        return np.arange(n)
    blocks = np.full((n, STRIDE, len(ARMS[task])), "", dtype=student.dtype)
    # Empty branches here ensure a mid-block miss is assigned to the NEXT
    # actionable decision, never to the earlier decision that preceded it.
    tags = recovery_signals(student, blocks)
    blocks.reshape(-1, len(ARMS[task]))[: len(student)] = student
    return choose(
        blocks, np.random.default_rng(seed), task=task, recovery=tags, budget=limit
    )


def choose(phases, rng, *, task="lift", recovery=None, budget=BUDGET, available=None):
    """Return sorted unique decision indices. Only count the first five valid labels.

    Accept legacy one-phase Lift traces as well as [decision, action, arm]
    arrays. Terminal padding is the empty string. Seed the supplied generator
    per episode, so worker scheduling cannot influence the result.
    """
    if task not in QUOTAS or budget < 1:
        raise ValueError("Expected a supported task and a positive query budget")
    blocks = np.asarray(phases)
    if blocks.ndim == 1:
        blocks = blocks[:, None, None]
    if blocks.ndim == 2:
        blocks = blocks[:, :, None]
    if blocks.ndim != 3 or blocks.shape[2] != len(ARMS[task]) or blocks.shape[1] == 0:
        raise ValueError("Expected phase windows in task arm order")
    blocks = blocks[:, :STRIDE]
    n, _, arms = blocks.shape
    if recovery is None:
        recovery = np.full((n, arms), "")
    recovery = np.asarray(recovery)
    if recovery.shape != (n, arms):
        raise ValueError("Expected one recovery tag per decision and arm")
    if available is None:
        available = np.ones(n, dtype=bool)
    if available.shape != (n,) or available.dtype != bool:
        raise ValueError("Expected one availability bit per decision")
    if available.sum() <= budget:
        return np.flatnonzero(available)

    chosen = np.zeros(n, dtype=bool)

    def take(eligible, count=1):
        candidates = np.flatnonzero(eligible & available & ~chosen)
        size = min(count, len(candidates), budget - int(chosen.sum()))
        if size:
            chosen[rng.choice(candidates, size=size, replace=False)] = True

    # Give each arm a chance before revisiting any arm. A shared decision
    # counts for both hands. Phase and time coverage can add further recoveries.
    for quota in range(1, 1 + RECOVERY_PRIORITY // arms):
        for a in range(arms):
            active = available & (recovery[:, a] != "")
            if (chosen & active).sum() < quota:
                kinds = recovery[:, a]
                serious = active & np.isin(kinds, ("miss", "drop", "regrasp"))
                pool = serious if (serious & ~chosen).any() else active
                unseen = pool & ~np.isin(kinds, kinds[chosen])
                take(unseen if unseen.any() else pool)

    covered = {}
    for label in QUOTAS[task]:
        for a in range(arms):
            matches = (blocks[:, :, a] == label) & available[:, None]
            present = matches.any(axis=1)
            covered[label, a] = present
            # Prefer a boundary whose continuation enters this phase, even
            # when no decision starts in it. Also cover one-step transitions.
            enters = (matches[:, 1:] & ~matches[:, :-1]).any(axis=1)
            priority = enters if enters.any() else present
            if not (priority & chosen).any():
                take(priority)

    for group in np.array_split(np.arange(n), min(n, TEMPORAL_BINS[task])):
        if not chosen[group].any():
            take(np.isin(np.arange(n), group))

    for (label, a), present in covered.items():
        missing = QUOTAS[task][label] - int((chosen & present).sum())
        if missing > 0:
            take(present, missing)
    # Pool grasp approach and closure when either was absent or short.
    if task == "lift":
        grasp = covered["close", 0] | covered["descend", 0]
        take(grasp, max(0, 5 - int((grasp & chosen).sum())))
    take(~chosen, budget)
    return np.flatnonzero(chosen)
