"""Named seed sets for the BC study. Held-out tests require a separately frozen model."""
import random

SETS = {"selection": (600000, 20), "development": (610000, 100),
        "confirmation": (620000, 100), "test": (700000, 100)}
FIXTURES = {"lift": [610005, 610080], "stack": [610046, 610055, 610061]}


def diagnostic_seeds(task):
    population = [s for s in range(610000, 610100) if all(s not in group for group in FIXTURES.values())]
    return FIXTURES[task] + sorted(random.Random(42).sample(population, 10))
