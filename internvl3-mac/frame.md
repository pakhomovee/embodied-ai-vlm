## Frame layout

- Upper area: 9 columns × 7 rows of square tiles (the map window). The player is in the center tile (column 5, row 4).
- Lower area: 9 × 2 tiles of inventory/status icons, each with a small number (count).
- Coordinates: columns 1–9 left→right, rows 1–7 top→bottom.

## Map tiles (one terrain type per tile; approximate looks)

- Grass: flat green texture.
- Sand: flat beige/yellow.
- Path: flat dark brownish-gray (cave floor, also left where stone was mined).
- Water: blue, wavy.
- Stone: gray rocky texture.
- Coal: gray stone with black dots.
- Iron: gray stone with orange/tan dots.
- Diamond: gray stone with white/light-cyan gems.
- Tree: round dark-green canopy with brown trunk, on grass.
- Lava: bright orange/red, glowing.
- Crafting table: brown wooden table with tools on top.
- Furnace: gray stone block with a dark opening/fire.
- Sapling (young plant): small green sprout on grass.
- Ripe plant: sapling with visible pink/red fruit.
- Tiles outside the world edge are black/empty. Report them as “void.”

## Entities (drawn on top of terrain)

- Player: small humanoid in the center. Report which way it faces (up/down/left/right) if visible.
- Zombie: green-skinned humanoid.
- Skeleton: gray/white bony humanoid, found on path (cave) areas.
- Cow: brown/white four-legged animal.
- Arrow: small thin projectile. Report its direction if visible.

## Inventory/status icons (bottom area)

- Stats (with number 0–9): health (red heart), food (meat/drumstick), drink (water drop), energy (lightning bolt).
- Items (shown only if count > 0, with count): sapling, wood, stone, coal, iron, diamond.
- Tools (shown if owned): wood/stone/iron pickaxe, wood/stone/iron sword.

## Lighting

- Day: normal colors.
- Night: the frame is darkened and noisy, and far tiles may be barely visible. Report “night/dark” and mark unreadable tiles as “unknown” instead of guessing.
