"""Generate versioned, simulator-labeled Craftax Classic scenes."""

import argparse
import base64
import hashlib
import json
import random
from dataclasses import dataclass, fields
from importlib.metadata import version
from pathlib import Path

import jax

from craftax_pilot import watch as w

BLOCKS = [
    "grass",
    "sand",
    "path",
    "tree",
    "water",
    "stone",
    "coal",
    "iron",
    "diamond",
    "crafting_table",
    "furnace",
    "plant",
    "ripe_plant",
    "lava",
]
DIRECTIONS = ["up", "right", "down", "left"]
SPLITS = {"dev": (41000, 1), "test": (75000, 2)}


@dataclass(frozen=True)
class Scenario:
    domain: str
    name: str
    action: str
    effect: str
    item: str
    front: str
    change: str
    values: tuple
    supplies: tuple = ()
    table: bool = False
    furnace: bool = False


CASES = [
    Scenario(
        "movement",
        "walkability",
        "forward",
        "change player position",
        "moved",
        "grass",
        "front",
        ("tree", "path"),
    ),
    Scenario(
        "harvesting",
        "chop_tree",
        "DO",
        "gain wood",
        "wood",
        "grass",
        "front",
        ("grass", "tree"),
    ),
    Scenario(
        "harvesting",
        "mine_stone",
        "DO",
        "gain stone",
        "stone",
        "stone",
        "wood_pickaxe",
        (0, 1),
    ),
    Scenario(
        "harvesting",
        "mine_coal",
        "DO",
        "gain coal",
        "coal",
        "coal",
        "wood_pickaxe",
        (0, 1),
    ),
    Scenario(
        "harvesting",
        "mine_iron",
        "DO",
        "gain iron",
        "iron",
        "iron",
        "stone_pickaxe",
        (0, 1),
        (("wood_pickaxe", 1),),
    ),
    Scenario(
        "harvesting",
        "mine_diamond",
        "DO",
        "gain diamond",
        "diamond",
        "diamond",
        "iron_pickaxe",
        (0, 1),
        (("wood_pickaxe", 1), ("stone_pickaxe", 1)),
    ),
    Scenario(
        "survival",
        "drink",
        "DO",
        "increase the drink meter",
        "drink",
        "grass",
        "front",
        ("sand", "water"),
    ),
    Scenario(
        "survival",
        "eat",
        "DO",
        "increase the food meter",
        "food",
        "grass",
        "front",
        ("plant", "ripe_plant"),
    ),
    Scenario(
        "survival", "rest", "SLEEP", "enter sleep", "sleep", "path", "energy", (9, 5)
    ),
    Scenario(
        "construction",
        "table_cost",
        "PLACE_TABLE",
        "place a new crafting table",
        "placed:crafting_table",
        "sand",
        "wood",
        (1, 2),
    ),
    Scenario(
        "construction",
        "table_surface",
        "PLACE_TABLE",
        "place a new crafting table",
        "placed:crafting_table",
        "grass",
        "front",
        ("stone", "grass"),
        (("wood", 3),),
    ),
    Scenario(
        "construction",
        "furnace_cost",
        "PLACE_FURNACE",
        "place a new furnace",
        "placed:furnace",
        "grass",
        "stone",
        (0, 1),
    ),
    Scenario(
        "construction",
        "bridge",
        "PLACE_STONE",
        "place a new stone block",
        "placed:stone",
        "water",
        "stone",
        (0, 1),
    ),
    Scenario(
        "construction",
        "plant_surface",
        "PLACE_PLANT",
        "plant a sapling",
        "placed:plant",
        "grass",
        "front",
        ("sand", "grass"),
        (("sapling", 1),),
    ),
    Scenario(
        "crafting",
        "table_range",
        "MAKE_WOOD_PICKAXE",
        "gain a wooden pickaxe",
        "wood_pickaxe",
        "grass",
        "table_range",
        (2, 1),
        (("wood", 1),),
    ),
    Scenario(
        "crafting",
        "stone_recipe",
        "MAKE_STONE_PICKAXE",
        "gain a stone pickaxe",
        "stone_pickaxe",
        "grass",
        "stone",
        (0, 1),
        (("wood", 2),),
        True,
    ),
    Scenario(
        "crafting",
        "iron_station",
        "MAKE_IRON_PICKAXE",
        "gain an iron pickaxe",
        "iron_pickaxe",
        "grass",
        "furnace_range",
        (2, 1),
        (("wood", 1), ("stone", 1), ("iron", 1), ("coal", 1)),
        True,
    ),
    Scenario(
        "crafting",
        "iron_fuel",
        "MAKE_IRON_SWORD",
        "gain an iron sword",
        "iron_sword",
        "sand",
        "coal",
        (0, 1),
        (("wood", 1), ("stone", 1), ("iron", 1)),
        True,
        True,
    ),
]


def dump(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def did_effect(effect, before, after, target):
    if effect == "moved":
        return bool((after.player_position != before.player_position).any())
    if effect == "sleep":
        return bool(after.is_sleeping)
    if effect in ("food", "drink"):
        attr = "player_" + effect
        return bool(getattr(after, attr) > getattr(before, attr))
    if effect.startswith("placed:"):
        block = w.BlockType[effect.split(":")[1].upper()].value
        return int(after.map[target]) == block and int(before.map[target]) != block
    return bool(getattr(after.inventory, effect) > getattr(before.inventory, effect))


def write_split(out, split, viewer, render, *, audit_scene=None):
    seed, repeats = SPLITS[split]
    rows = []
    keys = []
    seen = set()
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    for rep in range(repeats):
        for index, case in enumerate(CASES):
            world_seed = seed + 100 * rep + index
            rng = random.Random(world_seed)
            _, base = viewer.env.reset(jax.random.key(world_seed), viewer.params)
            y, x = map(int, base.player_position)
            facing = DIRECTIONS[(index + rep + (seed // 1000)) % 4]
            direction = w.Action[facing.upper()]
            dy, dx = map(int, w.DIRECTIONS[direction.value])
            target = (y + dy, x + dx)
            grid = base.map.at[y - 2 : y + 3, x - 2 : x + 3].set(
                w.BlockType.GRASS.value
            )
            # Fixed within a pair; visual distractors vary across world seeds.
            for name in DIRECTIONS:
                oy, ox = map(int, w.DIRECTIONS[w.Action[name.upper()].value])
                grid = grid.at[y + oy, x + ox].set(
                    w.BlockType[rng.choice(BLOCKS[:9]).upper()].value
                )
            sy, sx = rng.choice([(-1, 1), (1, 1), (-1, -1), (1, -1)])
            # Vary an irrelevant inventory slot even for the same mechanic.
            distractor = rng.randint(1, 5)
            effects = []
            for variant, value in enumerate(case.values):
                player_map = grid
                front = value if case.change == "front" else case.front
                player_map = player_map.at[target].set(w.BlockType[front.upper()].value)
                for station, enabled, oy, ox in (
                    ("table", case.table, sy, sx),
                    ("furnace", case.furnace, -sy, -sx),
                ):
                    distance = (
                        value if case.change == station + "_range" else int(enabled)
                    )
                    if distance:
                        block = (
                            w.BlockType.CRAFTING_TABLE
                            if station == "table"
                            else w.BlockType.FURNACE
                        )
                        player_map = player_map.at[
                            y + oy * distance, x + ox * distance
                        ].set(block.value)
                supplies = {"diamond": distractor, **dict(case.supplies)}
                if case.change in {f.name for f in fields(base.inventory)}:
                    supplies[case.change] = value
                world = base.replace(
                    map=player_map,
                    player_direction=direction.value,
                    inventory=base.inventory.replace(**supplies),
                    player_energy=value if case.change == "energy" else 7,
                    player_food=4,
                    player_drink=4,
                )
                action = (
                    direction if case.action == "forward" else w.Action[case.action]
                )
                _, after, *_ = viewer.env.step(
                    jax.random.key(world_seed), world, action.value, viewer.params
                )
                yes = did_effect(case.item, world, after, target)
                effects.append(yes)
                frame = base64.b64decode(w.frame_url(render(world)).split(",", 1)[1])
                digest = hashlib.sha256(frame).hexdigest()
                if digest in seen:
                    raise ValueError("Duplicate screenshot")
                seen.add(digest)
                imagefile = "images/" + digest + ".png"
                (out / imagefile).write_bytes(frame)
                inv = {
                    f.name: int(getattr(world.inventory, f.name))
                    for f in fields(world.inventory)
                }
                queried_item = (
                    case.change
                    if case.change in inv
                    else (next(iter(dict(case.supplies)), "diamond"))
                )
                perception = {"facing": facing, "count": inv[queried_item]}
                for name in DIRECTIONS:
                    oy, ox = map(int, w.DIRECTIONS[w.Action[name.upper()].value])
                    perception[name] = w.BlockType(
                        int(world.map[y + oy, x + ox])
                    ).name.lower()
                nearby = {
                    w.BlockType(int(world.map[y + int(oy), x + int(ox)]))
                    for oy, ox in w.CLOSE_BLOCKS
                }
                facts = (
                    f"Awake, no mobs. Facing {facing}; directly ahead: {front}. Energy {int(world.player_energy)}, food 4, drink 4. "
                    f"Table within one tile including diagonals: {w.BlockType.CRAFTING_TABLE in nearby}. "
                    f"Furnace within one tile including diagonals: {w.BlockType.FURNACE in nearby}. Inventory counts: {dump(inv)}."
                )
                if audit_scene is not None:
                    audit_scene(case, world_seed, variant, world, target, action, facts, digest, yes)
                question = (
                    f"In Craftax Classic, would taking {action.name} once from this state {case.effect}? "
                    'Return only a JSON object with one boolean field named "yes".'
                )
                read = (
                    f"Read the current Craftax Classic screen. Return only a JSON object. Set count to the exact number of {queried_item} "
                    "in inventory. Set facing to up, right, down, or left. Set up, right, down and left to the block one cell from "
                    "the player in each direction. Use block names from this vocabulary: "
                    + ", ".join(BLOCKS)
                    + "."
                )
                for track, prompt, observed, label in [
                    ("perception", read, imagefile, perception),
                    ("visual_mechanics", question, imagefile, {"yes": yes}),
                    ("stated_mechanics", facts + "\n" + question, None, {"yes": yes}),
                ]:
                    cid = hashlib.sha256(
                        f"v1/{split}/{world_seed}/{variant}/{track}".encode()
                    ).hexdigest()[:20]
                    rows.append(
                        {"id": cid, "track": track, "prompt": prompt, "image": observed}
                    )
                    keys.append(
                        {
                            "id": cid,
                            "track": track,
                            "domain": case.domain,
                            "mechanic": case.name,
                            "pair": world_seed,
                            "scene": digest,
                            "expected": label,
                        }
                    )
            if effects != [False, True]:
                raise ValueError(
                    f"{split} {case.name} invalid simulator contrast: {effects}"
                )
    random.Random(seed).shuffle(rows)
    for name, entries in (("questions", rows), ("key", keys)):
        (out / f"{split}.{name}.jsonl").write_text(
            "".join(dump(item) + "\n" for item in entries)
        )
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    viewer = w.Viewer()
    render = jax.jit(viewer.env.get_obs)
    dev = write_split(out, "dev", viewer, render)
    test = write_split(out, "test", viewer, render)
    if dev & test:
        raise ValueError("Image overlap across splits")
    fingerprints = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.glob("*.jsonl"))
        if p.name.startswith(("dev.", "test."))
    }
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "craftax": version("craftax"),
                "jax": version("jax"),
                "scenes": {"dev": len(dev), "test": len(test)},
                "sha256": fingerprints,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
