"""Precommitted rows for development or sealed wall-controller evaluation.

Roles and physics never change in response to controller outcomes. Fixed
regressions retain their original seeds and explicit shapes even when the
sampler changes. An event without its required evidence is incomplete.
"""

from dataclasses import dataclass
from itertools import product

from assessment import Case
from handoffs import PHASES

STRESS = ("strong", "large", "extreme")
SEVERITIES = ("moderate", *STRESS)
RECOVERIES = (
    "miss",
    "stall",
    "drop",
    "shift",
    "stuck",
    "offset",
    "slide",
    "wrong",
    "neighbor",
    "loaded_x",
    "loaded_y",
    "overshoot",
)
SHAPES = (
    (1, 1),
    (2, 3, 2, 1),
    (5, 1, 2),
    (2, 1, 5),
    (1, 1, 1, 1, 1, 1, 1, 1),
    (4, 4),
    (4, 1, 1, 1, 1),
    (1, 5, 2),
)
COLD = ((2, 1), (1, 2), (2, 2), (3, 1), (1, 3), (2, 1, 2), (4, 1), (1, 4), (5, 1, 2), (1, 1))
CORNERS = tuple(product((0.7, 1.3), repeat=3))
# Previously observed sources of interference, loading and stalled recovery.
# These are openly declared regressions and never earn held-out credit.
PRIOR = (
    (109, "moderate", (1, 1, 1, 4), "reset"),
    (40038, "moderate", (4, 3, 1), "reset"),
    (40095, "moderate", (2, 1, 5), "reset"),
    (40091, "moderate", (2, 5), "reset"),
    (50040, "strong", (4, 4), "reset"),
    (60062, "moderate", (4, 4), "reset"),
    (60023, "moderate", (3, 5), "reset"),
    (60018, "strong", (2, 4), "reset"),
    (61008, "large", (1, 1), "inward"),
    (65001, "large", (1, 1), "stage"),
    (65001, "extreme", (1, 1), "overshoot"),
    (1701, "moderate", (2, 1), "loaded_y"),
)


@dataclass(frozen=True)
class Row:
    name: str
    cases: tuple


def fixed(base):
    """Disjoint fixed rows exercising each physical severity."""
    for tier in SEVERITIES:
        fixtures = [Case(base + i, tier, s, suite="fixed") for i, s in enumerate(SHAPES)]
        for j, color in enumerate(("red", "green", "yellow", "blue")):
            heights = SHAPES[(2, 3, 5, 6)[j]]
            mono = tuple((color,) * n for n in heights)
            fixtures.append(Case(base + 10 + j, tier, heights, wall=mono, suite="fixed"))
        yield Row("shape-" + tier, tuple(fixtures))
        yield Row(
            "tower-" + tier, tuple(Case(base + 20 + n, tier, (n,), suite="fixed") for n in range(1, 6))
        )
    yield Row(
        "known-regressions",
        tuple(
            Case(seed, tier, shape, event, seed % 3, suite="regression")
            for seed, tier, shape, event in PRIOR
        ),
    )


def fixture_shape(event, index):
    if event in ("loaded_x", "loaded_y", "neighbor", "shift", "slide", "inward_loaded"):
        return (2, 1)
    if event in ("nudge", "overshoot", "inward"):
        return (1, 1)
    if event in ("wrong", "offset"):
        return ((2, 1), (1, 2), (2, 2))[index % 3]
    return COLD[index % len(COLD)]


def build(block=0, *, pilot=False, size=100):
    """Pair the layout, disturbance innovations and event across severities."""
    if not 0 <= block < 100 or (not pilot and size != 100) or not 1 <= size <= 100:
        raise ValueError("formal rows have exactly 100 cases, block must be in 0..99")
    base = (100000 if pilot else 1_000_000) + block * 8000
    suite = "development" if pilot else "qualification"
    yield from fixed(base)
    yield Row("distribution", tuple(Case(base + 100 + i, suite=suite) for i in range(size)))
    for tier in SEVERITIES:
        yield Row("reset-" + tier, tuple(Case(base + 200 + i, tier, suite=suite) for i in range(size)))
    for phase, events, origin in (("takeover", PHASES, 1000), ("recovery", RECOVERIES, 3000)):
        for channel, event in enumerate(events):
            for tier in STRESS:
                cases = tuple(
                    Case(
                        base + origin + 100 * channel + i,
                        tier,
                        fixture_shape(event, i),
                        event,
                        i % 3,
                        suite=suite,
                    )
                    for i in range(size)
                )
                yield Row(phase + "-" + event + "-" + tier, cases)
    for tier in STRESS:
        events = ("inward", "inward_loaded", "slide", "neighbor")
        trials = []
        for i in range(size):
            e = events[i % 4]
            w, j, t = CORNERS[(i // 4) % 8]
            # First 32 cases predeclare the eight corners at maximum lag.
            # The remaining draws use the normal continuous material ranges.
            options = None
            if i < 32:
                options = dict(
                    wood=w,
                    jaw=j,
                    table=t,
                    delay=dict(strong=4, large=6, extreme=8)[tier],
                    servo_ticks=6,
                )
            trials.append(Case(base + 5000 + i, tier, fixture_shape(e, i), e, i % 3, options, suite))
        yield Row("nudge-" + tier, tuple(trials))


def cases_and_ranges(rows):
    ranges = {}
    cases = []
    for row in rows:
        if row.name in ranges or not row.cases:
            raise ValueError("duplicate or empty row")
        start = len(cases)
        cases.extend(row.cases)
        ranges[row.name] = [start, len(cases)]
    return cases, ranges
