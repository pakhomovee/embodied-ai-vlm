"""Rules, output format and per-turn messages shown to the model."""

RULES = """You are playing Craftax-Classic, a 2D survival game (a Crafter port). You see a
64x64 top-down map with a local view around you. Goal: survive and unlock as
many achievements as possible.

ACTIONS (17)
NOOP, LEFT, RIGHT, UP, DOWN (move/face a direction), DO (interact with the
facing tile), SLEEP, PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT,
MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE, MAKE_WOOD_SWORD,
MAKE_STONE_SWORD, MAKE_IRON_SWORD.

STATS (each max 9)
Health, Food, Drink, Energy. Food, drink, and energy slowly decrease. If any
reaches 0, health drains; if all are above 0, health regenerates. Health 0 = death.

DO (facing a tile)
- Tree: collect wood
- Stone: collect stone (needs wood pickaxe)
- Coal: collect coal (needs wood pickaxe)
- Iron: collect iron (needs stone pickaxe)
- Diamond: collect diamond (needs iron pickaxe)
- Water: drink
- Grass: small chance of a sapling
- Ripe plant: eat it (restores food); unripe plants shouldn't be eaten
- Cow: hit repeatedly to kill and eat (restores food)
- Zombie/skeleton: attack it

CRAFTING (table must be nearby; iron tools also need a nearby furnace)
- PLACE_TABLE: needs wood
- PLACE_FURNACE: needs stone, near a table
- PLACE_PLANT: needs a sapling, on grass (protect it from cows/zombies)
- PLACE_STONE: needs stone; can block enemies or cover water/lava
- Wood pickaxe / wood sword: wood
- Stone pickaxe / stone sword: wood + stone
- Iron pickaxe / iron sword: wood + stone + coal + iron
Better swords deal more damage (none < wood < stone < iron).

HAZARDS
- Lava (in caves) is instant death. Never walk onto it; check tiles before moving.
- Zombies spawn on grass, more at night; they hit hard, especially if you sleep.
- Skeletons live in dark cave tunnels and shoot arrows.
- Night limits visibility.

SLEEPING
Sleep restores energy but leaves you vulnerable. Only sleep when enclosed
(e.g. surrounded by placed stone) or safe. You wake when energy is restored or
when attacked.

SUGGESTED PROGRESSION
Collect wood -> place table -> wood pickaxe/sword -> collect sapling, plant it,
eat it later -> stone -> stone pickaxe/sword + furnace -> coal + iron -> iron
pickaxe/sword -> diamond. Keep food, drink, and energy topped up along the way.

OUTPUT FORMAT
Each turn you receive the result of your previous action and an image of the
current state. Think first, then end your reply with exactly one JSON object
with a single entry, the action name, for example:
{"action": "DO"}"""

# Appended to RULES for profiles with player_thinking.
THINKING_STYLE = """
THINKING
Think in the first person: you are the player in this world (e.g. "I need wood, so I will walk to that tree").
Do not mention these rules or hints (such as the suggested progression) in your thinking; reason as if the ideas
are your own."""

# InternVL3.5's thinking mode is enabled by this exact system prompt (model card, "Thinking Mode").
INTERNVL_THINKING = """You are an AI assistant that rigorously follows this response protocol:

1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."""


def first_turn(image_stream=False):
    if image_stream:
        # Same wording the two-frame model saw in training for missing history.
        return ("The episode starts now. Previous observation available: no; both image slots repeat the current frame.")
    return "The episode starts now. This is the current state."


REWARD_LABELS = {
    "reward": "game",
    "shaping": "item progress",
    "penalty": "thinking hit the {cap}-token cap",
    "invalid_penalty": "no valid action",
    "no_effect_penalty": "action changed nothing",
}


def reward_text(reward, parts, think_cap, labels=None):
    """'Reward: <total> (game +x; <other non-zero parts>).' The game part is always shown. `labels` names parts that
    REWARD_LABELS does not know (a run's reward rules); a part without a label is shown by its key."""
    if parts is None:
        return f"Reward: {reward:+.2f}."
    names = REWARD_LABELS | (labels or {})
    total = sum(parts.values())
    shown = [f"{names.get(k, k.replace('_', ' ')).format(cap=think_cap)} {v:+.2f}" for k, v in parts.items()
             if k == "reward" or abs(v) > 1e-9]
    return f"Reward: {total:+.2f} ({'; '.join(shown)})."


def feedback(step, action, valid, result, reward, new_achievements, total_achievements, image_stream=False,
             parts=None, think_cap=None, labels=None):
    """`parts` (reward by part) makes the reward line show the RL reward and its parts; `labels` names new parts."""
    lines = []
    if not valid:
        lines.append("Your last reply did not end with a valid action JSON, so NOOP was taken.")
    lines.append(f"Step {step}. Action: {action}. Result: {result}.")
    lines.append(reward_text(reward, parts, think_cap, labels)
                 + (f" New achievements: {', '.join(new_achievements)}." if new_achievements else ""))
    if image_stream:
        lines.append(f"Achievements unlocked so far: {total_achievements}/22. Previous observation available: yes. "
                     "Image 1 is the state before your action, image 2 is the current state.")
    else:
        lines.append(f"Achievements unlocked so far: {total_achievements}/22. This is the current state.")
    return "\n".join(lines)
