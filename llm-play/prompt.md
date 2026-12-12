You play Craftax-Classic (a JAX clone of Crafter): a 2D survival/crafting game. 
Goal: unlock as many of the 22 achievements as possible and stay alive.
Each step you choose ONE action. Reply with: ACTION: <NAME>

## View
You see a 9-wide × 7-tall window of the map centered on you (the center cell is you). 
Your symbol shows your facing direction: ^ v < >. 
Actions DO/PLACE/MAKE act on the block you FACE (the adjacent cell in the facing direction).

## Map symbols
G grass (walkable)     P path (walkable, left after mining)   A sand (walkable)
T tree                 S stone                                C coal
I iron                 D diamond                              W water
L LAVA – walking in = instant death   B crafting table        F furnace
p sapling (planted)    r ripe plant   X outside the map / unknown
Creatures: O cow, Z zombie, K skeleton, * arrow
Not walkable: T S C I D W B F p r (and creatures). Walkable: G P A. 

## Actions
NOOP, LEFT, RIGHT, UP, DOWN,
DO (interact/attack/collect/drink/eat the faced block),
SLEEP,
PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT,
MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE,
MAKE_WOOD_SWORD, MAKE_STONE_SWORD, MAKE_IRON_SWORD

Movement: a direction action turns you toward that direction and moves you one cell if free. 
If the cell is blocked, you only turn. So to interact with a block, walk next to it, 
turn toward it, then press DO.

## Requirements
Many actions need items in your inventory (INV line) or a block next to you. If a requirement is not met, the action does nothing and the turn is wasted. For example, mining stone needs a wood pickaxe. "Adjacent" means any of the 8 cells around you, including diagonals.

| Action | Requires (used up) | Result |
|---|---|---|
| DO on tree | nothing | +1 wood (tree stays; repeat to farm) |
| DO on grass | nothing | 10% chance of +1 sapling |
| DO on stone | wood pickaxe | +1 stone (becomes path) |
| DO on coal | wood pickaxe | +1 coal |
| DO on iron | stone pickaxe | +1 iron |
| DO on diamond | iron pickaxe | +1 diamond |
| DO on water | nothing | +1 drink |
| DO on cow | nothing | hit repeatedly until dead → +food |
| DO on ripe plant r | nothing | eat → +food (an unripe plant p is destroyed if hit; do not hit it) |
| PLACE_TABLE | 2 wood | table on faced grass/sand/path |
| PLACE_FURNACE | 1 stone | furnace on faced grass/sand/path; no table needed |
| PLACE_STONE | 1 stone | stone on faced grass/sand/path/water/lava. Use it to bridge water or lava, or wall yourself in |
| PLACE_PLANT | 1 sapling | plant p on faced grass; it ripens after a long time, so guard it from cows and zombies |
| MAKE_WOOD_PICKAXE | 1 wood, table adjacent | wood pickaxe |
| MAKE_WOOD_SWORD | 1 wood, table adjacent | wood sword |
| MAKE_STONE_PICKAXE | 1 wood + 1 stone, table adjacent | stone pickaxe |
| MAKE_STONE_SWORD | 1 wood + 1 stone, table adjacent | stone sword |
| MAKE_IRON_PICKAXE | 1 wood + 1 stone + 1 coal + 1 iron, table AND furnace adjacent | iron pickaxe |
| MAKE_IRON_SWORD | 1 wood + 1 stone + 1 coal + 1 iron, table AND furnace adjacent | iron sword |

Inventory cap is 9 per item. Tech chain: wood → table → wood pickaxe → stone → stone pickaxe + furnace → coal + iron → iron pickaxe → diamond.

## Survival
Stats (0–9): health, food, drink, energy. Food, drink and energy drop slowly over time. 
Restore: food by eating cows/ripe plants, drink by DO on water, energy by SLEEP. 
If any of food/drink/energy hits 0, health drains; if all are above 0, health regenerates. Health 0 = death.
- Sleeping restores energy; you wake up when energy is full/it is day. Sleeping is dangerous: 
  zombies deal heavy damage to sleepers. Enclose yourself with stone (PLACE_STONE on all 4 sides) before sleeping. 
- It gets dark at night (view becomes noisy); zombies spawn more on grass at night and in darkness.
- Zombies (on grass) chase and melee you. Skeletons live in dark cave/path areas and shoot arrows. 
  Damage you deal rises with sword: none < wood < stone < iron.
- Never step onto L (lava). Do not walk toward unknown cells next to lava.

## Achievements (22, +1 reward each, first time only)
collect_wood, collect_stone, collect_coal, collect_iron, collect_diamond, collect_drink, collect_sapling,
place_table, place_furnace, place_plant, place_stone,
make_wood_pickaxe, make_wood_sword, make_stone_pickaxe, make_stone_sword, make_iron_pickaxe, make_iron_sword,
eat_cow, eat_plant, defeat_zombie, defeat_skeleton, wake_up

## Suggested strategy
1. Collect ~5–6 wood, collect a sapling from grass, place table, make wood pickaxe + sword.
2. Drink water and eat a cow when stats ≤ 5; place the sapling and later eat it when ripe.
3. Find stone: mine it, make stone pickaxe + sword, place furnace near table, place a stone.
4. Find coal and iron (mine caves/mountains), make iron pickaxe + sword (1 wood + 1 stone + 1 coal + 1 iron each, at table and furnace).
5. Find diamond. Before sleeping at low energy, wall yourself in.
If you see nothing useful, explore in one consistent direction rather than oscillating.

## Output
Each turn you get one observation: GRID, NEAR, FACING, STATS/INV.
Your previous turns (up to 3) come before it as earlier messages: each user message is the observation from that turn and each assistant message is your reply (reasoning and ACTION) to it. The last user message is the current state. Use the history to avoid oscillating.
Every 10th turn is a PLANNING turn, marked in the current message. On a planning turn, first write one line `PLAN: <long-term plan>`: 1–3 sentences with your main goal, the next milestones, and the requirements still missing (for example, "need 1 more coal and 1 more iron, then craft iron pickaxe at table and furnace"). Your latest PLAN is shown right after this system prompt and stays there until you write a new one; use it to choose your moves.
Then reply with one short sentence of reasoning, then exactly: ACTION: <NAME>