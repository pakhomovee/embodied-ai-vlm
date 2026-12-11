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

## Collecting (DO on faced block)
- Tree → +1 wood (tree stays; repeat to farm)
- Grass → 10% chance of +1 sapling
- Stone → +1 stone (needs wood pickaxe; becomes path)
- Coal → +1 coal (needs wood pickaxe)
- Iron → +1 iron (needs stone pickaxe)
- Diamond → +1 diamond (needs iron pickaxe)
- Water → +1 drink
- Cow → hit repeatedly until dead → +food
- Ripe plant r → eat → +food (an unripe plant p is destroyed if hit; do not hit it)
Inventory cap is 9 per item.

## Placing
- PLACE_TABLE: needs wood (≥1; verify exact count), target must be grass/sand/path
- PLACE_FURNACE: needs stone (≥1; verify), a table nearby, target grass/sand/path
- PLACE_PLANT: needs sapling, target must be grass. Plant ripens after a long time; guard it from cows/zombies.
- PLACE_STONE: needs 1 stone; target grass/sand/path/water/lava. Use it to bridge water or lava, or wall yourself in.

## Crafting (you must be next to a table; iron tools also need a furnace nearby)
- MAKE_WOOD_PICKAXE / MAKE_WOOD_SWORD: 1 wood each
- MAKE_STONE_PICKAXE / MAKE_STONE_SWORD: 1 wood + 1 stone each
- MAKE_IRON_PICKAXE / MAKE_IRON_SWORD: 1 wood + 1 coal + 1 iron each (table AND furnace nearby)
Tech chain: wood → table → wood pickaxe → stone → stone pickaxe + furnace → coal + iron → iron pickaxe → diamond.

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
4. Find coal and iron (mine caves/mountains), make iron pickaxe + sword (1 wood+1 coal+1 iron each).
5. Find diamond. Before sleeping at low energy, wall yourself in.
If you see nothing useful, explore in one consistent direction rather than oscillating.

## Output
Each turn you get GRID, NEAR, FACING, STATS/INV, LAST. 
Reply with at most one short sentence of reasoning, then exactly: ACTION: <NAME>