"""Craftax-Classic with the standard reward, 64-pixel frames and a text outcome for every step."""
import io
import os
from dataclasses import fields

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
from PIL import Image
from craftax.craftax_classic.constants import (BLOCK_PIXEL_SIZE_AGENT, BLOCK_PIXEL_SIZE_HUMAN, BLOCK_PIXEL_SIZE_IMG,
                                               DIRECTIONS, Achievement, Action, BlockType)
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer
from craftax.craftax_env import make_craftax_env_from_name

ACTIONS = [a.name for a in Action]
ACHIEVEMENTS = [a.name for a in Achievement]
MOVES = {Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN}
STATS = ("health", "food", "drink", "energy")


class Craftax:
    """Jitted reset, step and render shared by every episode in the process."""

    def __init__(self, tile_pixels=BLOCK_PIXEL_SIZE_HUMAN):
        # Same dynamics and reward as the pixel env; the symbolic observation is cheap and unused.
        self.env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
        self.params = self.env.default_params
        self._reset = jax.jit(self.env.reset)
        self._step = jax.jit(self.env.step)

        def unlocks_after(step_key, state, action):
            _, after, _, _, _ = self.env.step(step_key, state, action, self.params)
            return after.achievements

        self._alternative_flags = jax.jit(jax.vmap(unlocks_after, in_axes=(None, None, 0)))
        # Craftax ships textures for 7, 16 and 64-pixel tiles only; other sizes are rendered at 64 and downscaled.
        native = tile_pixels in (BLOCK_PIXEL_SIZE_AGENT, BLOCK_PIXEL_SIZE_IMG, BLOCK_PIXEL_SIZE_HUMAN)
        self._render = jax.jit(make_craftax_pixel_renderer(tile_pixels if native else BLOCK_PIXEL_SIZE_HUMAN))
        self.scale = None if native else tile_pixels / BLOCK_PIXEL_SIZE_HUMAN

    def reset(self, seed):
        key, reset_key = jax.random.split(jax.random.key(seed))
        _, state = self._reset(reset_key, self.params)
        return key, state

    def step(self, key, state, action):
        key, step_key = jax.random.split(key)
        _, after, reward, done, _ = self._step(step_key, state, Action[action].value, self.params)
        return key, after, float(reward), bool(done)

    def action_achievements(self, key, state):
        """One counterfactual transition per legal action, all using the real next-transition RNG."""
        _, step_key = jax.random.split(key)
        actions = np.asarray([a.value for a in Action], dtype=np.int32)
        return np.asarray(self._alternative_flags(step_key, state, actions), dtype=bool)

    def png(self, state):
        frame = np.asarray(self._render(state))
        image = Image.fromarray(np.uint8(np.clip(np.rint(frame), 0, 255)))
        if self.scale:
            image = image.resize((round(image.width * self.scale), round(image.height * self.scale)), Image.BOX)
        buf = io.BytesIO()
        image.save(buf, "PNG", compress_level=1)
        return buf.getvalue()

    def warmup(self):
        key, state = self.reset(0)
        self.step(key, state, "NOOP")
        self.png(state)


def stats(state):
    return {name: int(getattr(state, "player_" + name)) for name in STATS} | {"sleeping": bool(state.is_sleeping)}


def inventory(state):
    return {f.name: int(getattr(state.inventory, f.name)) for f in fields(state.inventory)}


def can_make_first_wood_pickaxe(state):
    if (bool(state.is_sleeping) or int(state.inventory.wood) < 1
            or bool(state.achievements[Achievement.MAKE_WOOD_PICKAXE.value])):
        return False
    from craftax.craftax_classic.constants import CLOSE_BLOCKS
    y, x = map(int, state.player_position)
    grid = np.asarray(state.map)
    return any(0 <= y + dy < grid.shape[0] and 0 <= x + dx < grid.shape[1]
               and grid[y + dy, x + dx] == BlockType.CRAFTING_TABLE.value
               for dy, dx in np.asarray(CLOSE_BLOCKS))


def unlocked(state):
    flags = np.asarray(state.achievements)
    return [name for name, flag in zip(ACHIEVEMENTS, flags) if flag]


def facing_target(state):
    target = np.asarray(state.player_position) + np.asarray(DIRECTIONS[int(state.player_direction)])
    if np.any(target < 0) or np.any(target >= np.asarray(state.map.shape)):
        return None, None
    return tuple(int(v) for v in target), BlockType(int(state.map[tuple(target)])).name.lower()


def mob_at(state, target):
    for group in ("zombies", "cows", "skeletons"):
        mobs = getattr(state, group)
        hit = np.asarray(mobs.mask) & (np.asarray(mobs.position) == np.asarray(target)).all(axis=1)
        if hit.any():
            return group[:-1]
    return None


def no_effect(action, before, after):
    """A non-NOOP action that changed nothing it can change (passive stat decay and map growth do not count).

    Never true for NOOP or while asleep. A blocked move that turns the player had an effect.
    """
    act = Action[action]
    if act == Action.NOOP or bool(before.is_sleeping):
        return False
    same = lambda a, b: np.array_equal(np.asarray(a), np.asarray(b))
    if not (same(before.player_position, after.player_position) and same(before.player_direction, after.player_direction)
            and same(before.is_sleeping, after.is_sleeping) and same(before.achievements, after.achievements)
            and inventory(before) == inventory(after)):
        return False
    target, tile = facing_target(before)
    if target is not None and int(after.map[target]) != int(before.map[target]):
        return False
    if act == Action.DO:
        if target is not None and mob_at(before, target):
            return False
        if int(after.player_food) > int(before.player_food) or int(after.player_drink) > int(before.player_drink):
            return False
    return True


def outcome(action, before, after):
    """Describe what one action changed, from the simulator state before and after it."""
    act = Action[action]
    if bool(before.is_sleeping):
        parts = ["you were asleep, so the action was ignored"]
        if not bool(after.is_sleeping):
            parts.append("you woke up")
    else:
        parts = []
        if act in MOVES:
            moved = np.any(np.asarray(after.player_position) != np.asarray(before.player_position))
            facing = Action(int(after.player_direction)).name
            parts.append(f"moved {act.name.lower()}" if moved else f"blocked, now facing {facing}")
        elif act == Action.DO:
            target, tile = facing_target(before)
            if target is None:
                parts.append("faced the edge of the map")
            else:
                mob = mob_at(before, target)
                parts.append(f"hit the {mob}" if mob else f"used DO on {tile}")
                _, tile_after = facing_target(after)
                if not mob and tile_after != tile:
                    parts.append(f"{tile} became {tile_after}")
        elif act == Action.SLEEP:
            parts.append("fell asleep" if bool(after.is_sleeping) else "could not sleep")
    inv_before, inv_after = inventory(before), inventory(after)
    for item, count in inv_after.items():
        if count != inv_before[item]:
            parts.append(f"{item} {count - inv_before[item]:+d}")
    s_before, s_after = stats(before), stats(after)
    for name in STATS:
        if s_after[name] != s_before[name]:
            parts.append(f"{name} {s_before[name]}->{s_after[name]}")
    if act not in MOVES | {Action.DO, Action.SLEEP, Action.NOOP} and not bool(before.is_sleeping) and inv_after == inv_before:
        parts.append("nothing happened (requirements not met)")
    return ", ".join(parts) or "no visible effect"
