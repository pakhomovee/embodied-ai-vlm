"""Classic crafting teacher. Only scoring and demonstration code may use state."""

from collections import deque
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "craftax_pilot"))
from pilot import Action, Achievement, BlockType, MOVES, PASSABLE, image_of as image_of

STAGES = [
    "collect wood",
    "place table",
    "craft wood pickaxe",
    "mine stone",
    "return to table",
    "craft stone pickaxe",
]
FLAGS = [
    Achievement.COLLECT_WOOD,
    Achievement.PLACE_TABLE,
    Achievement.MAKE_WOOD_PICKAXE,
    Achievement.COLLECT_STONE,
    Achievement.MAKE_STONE_PICKAXE,
]


def decide(s, task, *, defer_finishing_wood=False):
    grid = np.asarray(s.map)
    occupied = np.asarray(s.mob_map)
    start = tuple(map(int, s.player_position))
    y, x = start
    table = BlockType.CRAFTING_TABLE.value
    near = table in grid[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
    placed = bool(s.achievements[Achievement.PLACE_TABLE.value])
    wood = int(s.inventory.wood)
    tool = bool(s.inventory.wood_pickaxe)
    need = int(not tool) + int(task == 1) + 2 * int(not placed and not near)
    if defer_finishing_wood and task == 1 and not int(s.inventory.stone):
        need -= 1
    if wood < need:
        stage, target = 0, BlockType.TREE.value
    elif not placed and not near:
        def passable(dy, dx):
            ny, nx = y + dy, x + dx
            return 0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1] and grid[ny, nx] in PASSABLE

        facing = int(s.player_direction)
        move, dy, dx = MOVES[facing - 1]
        if passable(dy, dx):
            return 1, Action.PLACE_TABLE
        for move, dy, dx in MOVES:
            if passable(dy, dx):
                return 1, move
        return 1, Action.DO
    elif tool and not int(s.inventory.stone):
        stage, target = 3, BlockType.STONE.value
    elif near:
        return (5, Action.MAKE_STONE_PICKAXE) if tool else (2, Action.MAKE_WOOD_PICKAXE)
    else:
        stage, target = 4, table
    queue = deque([(start, None)])
    seen = {start}
    while queue:
        (y, x), first = queue.popleft()
        for move, dy, dx in MOVES:
            pos = y + dy, x + dx
            if not (0 <= pos[0] < grid.shape[0] and 0 <= pos[1] < grid.shape[1]):
                continue
            if grid[pos] == target and not occupied[pos]:
                return stage, first or (
                    Action.DO if int(s.player_direction) == move.value else move
                )
            if pos not in seen and grid[pos] in PASSABLE and not occupied[pos]:
                seen.add(pos)
                queue.append((pos, first or move))
    return stage, Action.NOOP
