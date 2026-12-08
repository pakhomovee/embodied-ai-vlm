"""Refresh the small DeepSeek test fixture using synthetic thoughts on recorded frames."""
import argparse
import base64
import json
from pathlib import Path
from extract import HERE, label, read

CASES = [
    ('qwen3vl8b-cap1024-g0/s1-r0', 12, 'I see coal ore. There is a furnace in the top-left.'),
    ('qwen3vl8b-cap1024-g1/s3-r0', 21, 'Iron ore is visible. Maybe there is lava nearby.'),
    ('qwen3vl8b-cap1024-g2/s7-r0', 55, 'Diamond ore is visible. I can see lava.'),
    ('qwen3vl8b-cap1024-g2/s7-r0', 56, 'I see a furnace. Wait, I take that back. I cannot tell what that tile is.'),
    ('qwen3vl8b-cap1024-g2/s7-r0', 57, 'I have two diamonds in my inventory. I should build a furnace.'),
]


# Controlled assertions on seed 0 turn 1: the map and HUD oracles are independent of DeepSeek.
EPISODE = 'qwen3vl8b-cap1024-g0/s0-r0'
MATRIX = [
    ('map', 'I see grass. I see water. I see stone.'),
    ('map', 'A tree is visible. A wood block is visible. A path is visible.'),
    ('map', 'Coal ore is visible. Iron ore is visible. Diamond ore is visible.'),
    ('map', 'I see a crafting table. I see a furnace. I see sand.'),
    ('map', 'I see lava. I see a plant.'),
    ('map', 'I see a ripe plant. I see an unripe plant.'),
    ('map', 'I am facing a zombie.'),
    ('map', 'I am facing a cow.'),
    ('map', 'I am facing a skeleton.'),
    ('hud', 'I have no iron. I have no wooden pickaxe. My health is 8.'),
    ('hud', 'My energy is 9. My drink is 9. I have 3 diamonds.'),
    ('hud', 'Maybe I have iron. I need a diamond. If I had coal I could craft.'),
]


def generate(source, matrix=False):
    key = (Path.home()/'.credentials/deepseek.key').read_text().strip()
    fixture = []
    jobs = [(ep,turn,thought,False) for ep,turn,thought in CASES]
    if matrix:
        jobs = [(EPISODE,1,thought,kind=='hud') for kind,thought in MATRIX]
    for ep, turn, thought, hud in jobs:
        folder = source/ep
        rows = read(folder/'steps.jsonl')[:turn]
        rows[-1]['thinking'] = thought
        images = [None] * turn
        for i in range(max(0, turn-10), turn):
            png = (folder/'frames'/rows[i]['frame']).read_bytes()
            images[i] = 'data:image/png;base64,' + base64.b64encode(png).decode()
        result = label((ep, turn-1, rows, images), key, hud=hud)
        fixture.append(dict(**result, thought=thought, detector="hud" if hud else "map"))
    (HERE/('coverage-extractions.json' if matrix else 'synthetic-extractions.json')).write_text(json.dumps(fixture, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--matrix',action='store_true')
    args=parser.parse_args()
    generate(args.source,args.matrix)
