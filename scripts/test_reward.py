"""Check reward.shaping on real Craftax states against the table in reward.py.

    /data/envs/harness/bin/python scripts/test_reward.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from craftax_rl.env import Craftax, facing_target, inventory, no_effect, outcome  # noqa: E402
from craftax_rl.reward import potential, shaping  # noqa: E402


def with_inv(state, **items):
    return state.replace(inventory=state.inventory.replace(**items))


def main():
    _, s = Craftax(16).reset(0)
    assert potential(s) == 0.0
    cases = [
        ("collect wood (0 -> 1)", dict(wood=0), dict(wood=1), 0.1),
        ("collect wood above the cap (3 -> 4)", dict(wood=3), dict(wood=4), 0.0),
        ("place table (-2 wood)", dict(wood=2), dict(wood=0), -0.2),
        ("wooden pickaxe (-1 wood)", dict(wood=1), dict(wood=0, wood_pickaxe=1), 0.2),
        ("stone pickaxe (-1 wood, -1 stone)", dict(wood=1, stone=1, wood_pickaxe=1),
         dict(wood=0, stone=0, wood_pickaxe=1, stone_pickaxe=1), 0.2),
        ("iron pickaxe (-1 each)", dict(wood=1, stone=1, coal=1, iron=1, stone_pickaxe=1),
         dict(stone_pickaxe=1, iron_pickaxe=1, wood=0, stone=0, coal=0, iron=0), 0.25),
        ("second table", dict(wood=3), dict(wood=1), -0.2),
        ("furnace (-1 stone)", dict(stone=1), dict(stone=0), -0.1),
    ]
    for name, before, after, want in cases:
        got = shaping(with_inv(s, **before), with_inv(s, **after))
        print(f"{name:40s} {got:+.2f} (want {want:+.2f})")
        assert abs(got - want) < 1e-6, name

    # No-effect rule on real steps.
    c = Craftax(16)
    key, s = c.reset(0)
    for action in ("NOOP", "LEFT", "DO", "PLACE_TABLE", "LEFT", "LEFT"):
        key, after, _, _ = c.step(key, s, action)
        target, tile = facing_target(s)
        print(f"{action:12s} facing {tile:10s} -> no_effect {no_effect(action, s, after)}  ({outcome(action, s, after)})")
        if action == "NOOP":
            assert not no_effect(action, s, after)
        if action == "PLACE_TABLE":
            assert no_effect(action, s, after)  # no wood at the start
        if action == "DO" and tile == "grass":  # grass sometimes gives a sapling
            assert no_effect(action, s, after) == (inventory(s) == inventory(after))
        s = after
    # A blocked move that does not turn the player: walk into the map edge until stuck.
    for _ in range(40):
        key, after, _, _ = c.step(key, s, "UP")
        stuck = no_effect("UP", s, after)
        s = after
        if stuck:
            break
    print(f"walking UP into an obstacle eventually has no effect: {stuck}")
    assert stuck
    print("PASS")


if __name__ == "__main__":
    main()
