"""Potential-based progress shaping for Craftax-Classic (Ng, Harada & Russell 1999).

Each step adds Phi(after) - Phi(before), so over an episode the bonuses sum to Phi(end) - Phi(start) and loops cannot
farm them. Phi reads only the inventory: resource counts are capped at what the recipes need (hoarding earns nothing)
and every tool is worth more than its ingredients.

With this table: wood (below 3) +0.1, table (-2 wood) -0.2, wooden pickaxe +0.2, stone pickaxe +0.2, iron pickaxe
+0.25, furnace (-1 stone) -0.1; swords and placed stone use ingredients that Phi values, so they cost shaping (Craftax's
first-time +1 still applies).
"""

# item -> (weight, cap); tools have cap 1.
SHAPING = {
    "wood": (0.1, 3),
    "stone": (0.1, 2),
    "coal": (0.15, 1),
    "iron": (0.2, 1),
    "wood_pickaxe": (0.3, 1),
    "stone_pickaxe": (0.4, 1),
    "iron_pickaxe": (0.8, 1),
}


def potential(state):
    inv = state.inventory
    return sum(w * min(int(getattr(inv, item)), cap) for item, (w, cap) in SHAPING.items())


def shaping(before, after):
    return round(potential(after) - potential(before), 6)
