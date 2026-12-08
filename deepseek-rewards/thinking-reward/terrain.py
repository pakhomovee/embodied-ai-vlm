"""Gameplay terrain IDs from Craftax-Classic BlockType (excluding sentinels)."""
TERRAIN = frozenset('grass water stone tree wood path coal iron diamond crafting_table furnace sand lava plant ripe_plant'.split())
MAP_OBJECTS = TERRAIN | {'unripe_plant'}
MOBS = frozenset({'cow', 'zombie', 'skeleton'})
SYNONYMS = {
    'crafting_table': r'crafting tables?|workbenches|workbench|crafting benches|crafting bench|tables?',
    'stone': r'stones?|rocks?',
    'grass': 'grass',
    'wood': r'wood(?:en)? (?:blocks?|tiles?)',
    'unripe_plant': r'unripe plants?',
    'ripe_plant': r'ripe plants?',
    'coal': r'coal(?: ore)?',
    'iron': r'iron(?: ore)?',
    'diamond': r'diamonds?(?: ore)?',
}

def observable_names(tile):
    """The predicates entailed by the object actually observed."""
    if tile == 'plant':
        return ('plant', 'unripe_plant')
    if tile == 'ripe_plant':
        return ('plant', 'ripe_plant')
    return (tile,)
