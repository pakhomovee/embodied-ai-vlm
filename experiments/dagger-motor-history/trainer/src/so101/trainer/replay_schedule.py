"""DAgger replay grouped by age, in 64-example updates."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ReplayPlan:
    # Each block has quotas for the current block, optional BC, then newest to oldest.
    history: tuple[range, ...]
    blocks: tuple[tuple[int, ...], ...]

    @property
    def steps(self):
        return sum(map(sum, self.blocks)) // 64


def age_replay_plan(round_number, replay_start, blocks, *, include_bc=True):
    """Double group width and halve its budget. Prorate partially filled groups."""
    if not 2 <= replay_start <= round_number or blocks < 1 or (include_bc and replay_start == round_number):
        raise ValueError("Invalid replay history or block count")
    history = []
    targets = [24_000, 12_000] if include_bc else [24_000]
    end, width, budget = round_number, 4, 12_000
    while end > replay_start:
        start = max(replay_start, end - width)
        history.append(range(start, end))
        targets.append(round(budget * (end - start) / width))
        end = start
        width *= 2
        budget /= 2

    # Round only the total to full batches. Absorb the small difference in
    # the 13–28 group when present, preserving both recent groups exactly.
    steps = round(sum(targets) / 64)
    balance = min(len(targets) - 1, 4 if include_bc else 3)

    def portion(total, index):
        return (index + 1) * total // blocks - index * total // blocks

    quotas = []
    for i in range(blocks):
        draws = [portion(n, i) for n in targets]
        draws[balance] += 64 * portion(steps, i) - sum(draws)
        if min(draws) < 0 or not sum(draws):
            raise ValueError("Too many blocks for the available replay history")
        quotas.append(tuple(draws))
    return ReplayPlan(tuple(history), tuple(quotas))


def source_schedule(quotas):
    """Spread each source across a block while balancing each task and batch."""
    if min(quotas) < 0 or sum(quotas) % 64 or not sum(quotas):
        raise ValueError("Expected nonnegative quotas totaling whole batches")
    by_task = [[], [], []]
    offset = 0
    for source, count in enumerate(quotas):
        for task, queue in enumerate(by_task):
            n = (count + 2 - (task - offset) % 3) // 3
            # The midpoints of n equal intervals keep rare sources spread out.
            queue.extend(((i + 0.5) / n, source) for i in range(n))
        offset = (offset + count) % 3
    streams = [iter(sorted(queue)) for queue in by_task]
    for step in range(sum(quotas) // 64):
        batch = []
        for j in range(64):
            task = (step + j) % 3
            _, source = next(streams[task])
            batch.append((source, task))
        yield batch


def heavy_replay_plan(round_number, first_round):
    """One source per round, newest first. Round the partial band only."""
    if not 1 <= first_round <= round_number:
        raise ValueError("Invalid first round")
    history = tuple(range(r, r + 1) for r in range(round_number - 1, first_round - 1, -1))
    quotas = [24_000]
    remaining, width = len(history), 2
    while remaining:
        n = min(remaining, width)
        total = 64 * round((sum(quotas) + 24_000 * n / width) / 64) - sum(quotas)
        per_round, extra = divmod(total, n)
        quotas.extend(per_round + (i < extra) for i in range(n))
        remaining -= n
        width *= 2
    # Identical fractions have the same rounded value. Break ties by older source.
    slots = sorted(((2*i + 1) / (2*q), -s)
                   for s, q in enumerate(quotas[1:], 1) for i in range(q))
    steps = sum(quotas) // 64
    blocks = []
    for b in range(5):
        lo = 64 * (b * steps // 5) - 4800 * b
        hi = 64 * ((b + 1) * steps // 5) - 4800 * (b + 1)
        counts = [4800] + [0] * len(history)
        for _, neg_source in slots[lo:hi]:
            counts[-neg_source] += 1
        blocks.append(tuple(counts))
    return ReplayPlan(history, tuple(blocks))


def rotated_schedule(quota, offset):
    for batch in source_schedule(quota):
        yield [(s, (t + offset) % 3) for s, t in batch]


def pass_boundary(schedule, size=800):
    """Index of first update that needs any prioritized draw."""
    counts = [0, 0, 0]
    for i, batch in enumerate(schedule):
        for source, task in batch:
            if source == 0:
                counts[task] += 1
                if counts[task] > size:
                    return i
    return len(schedule)
