"""First unlock bonus by longest required achievement chain in Craftax Classic."""
DEPTH = {
    "COLLECT_WOOD": 0, "COLLECT_SAPLING": 0, "COLLECT_DRINK": 0,
    "EAT_COW": 0, "DEFEAT_ZOMBIE": 0, "DEFEAT_SKELETON": 0, "WAKE_UP": 0,
    "PLACE_TABLE": 1, "PLACE_PLANT": 1,
    "MAKE_WOOD_PICKAXE": 2, "MAKE_WOOD_SWORD": 2, "EAT_PLANT": 2,
    "COLLECT_STONE": 3, "COLLECT_COAL": 3,
    "PLACE_STONE": 4, "PLACE_FURNACE": 4, "MAKE_STONE_PICKAXE": 4, "MAKE_STONE_SWORD": 4,
    "COLLECT_IRON": 5,
    "MAKE_IRON_PICKAXE": 6, "MAKE_IRON_SWORD": 6,
    "COLLECT_DIAMOND": 7,
}
LABELS = {"achievement_depth": "achievement dependency bonus"}


def rules(ctx):
    parts = dict(ctx.parts)
    parts["achievement_depth"] = 0.25 * sum(DEPTH[name] for name in ctx.new_achievements)
    return parts
