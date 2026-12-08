"""Reconstruct genuine pre-action observations; publish JSONL only after all checks pass."""
import argparse
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from craftax_rl.env import Action, BlockType, Craftax, inventory, stats


def visible_state(state):
    y,x = map(int,state.player_position)
    terrain = np.asarray(state.map)
    grid = [[BlockType(int(terrain[yy,xx])).name.lower()
             if 0 <= yy < terrain.shape[0] and 0 <= xx < terrain.shape[1] else 'out_of_bounds'
             for xx in range(x-4,x+5)] for yy in range(y-3,y+4)]
    mobs = {}
    for kind in ('cow','zombie','skeleton'):
        group = getattr(state,kind+'s')
        for yy,xx in np.asarray(group.position)[np.asarray(group.mask,dtype=bool)]:
            dx,dy = int(xx)-x,int(yy)-y
            if abs(dx)<=4 and abs(dy)<=3:
                mobs.setdefault(kind,[]).append([dx,dy])
    return dict(grid=grid,mobs=mobs,facing=Action(int(state.player_direction)).name.lower())


def check_frame(game,state,path):
    with Image.open(io.BytesIO(game.png(state))) as actual, Image.open(path) as expected:
        if not np.array_equal(np.asarray(actual.convert('RGB')),np.asarray(expected.convert('RGB'))):
            raise ValueError(f'frame mismatch: {path}')


def export(source, output):
    paths=sorted(source.glob('qwen*/s*/steps.jsonl'))
    if not paths:
        raise ValueError(f'no recordings found under {source}')
    games={}
    output.parent.mkdir(parents=True,exist_ok=True)
    total=0
    with tempfile.NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as out:
        tmp=Path(out.name)
        try:
            for path in paths:
                folder=path.parent
                meta=json.loads((folder/'meta.json').read_text())
                size=meta['profile']['tile_pixels']
                if size not in games:
                    games[size]=Craftax(tile_pixels=size)
                game=games[size]
                key,state=game.reset(meta['seed'])
                for action in meta.get('prefix_actions', []):
                    key,state,_,done=game.step(key,state,action)
                    if done:
                        raise ValueError(f'terminal prefix in {folder}')
                for i,line in enumerate(path.read_text().splitlines(),1):
                    r=json.loads(line)
                    if r['step']!=i-1 or stats(state)!=r['stats'] or inventory(state)!=r['inventory']:
                        raise ValueError(f'index or HUD mismatch: {path}, turn {i}')
                    check_frame(game,state,folder/'frames'/r['frame'])
                    out.write(json.dumps(dict(ep=folder.relative_to(source).as_posix(),turn=i,**visible_state(state)))+'\n')
                    key,state,_,_=game.step(key,state,r['action'])
                    total+=1
                check_frame(game,state,folder/'frames'/meta['final_frame'])
            out.flush()
            os.replace(tmp,output)
        finally:
            tmp.unlink(missing_ok=True)
    print(f'{len(paths)} episodes, {total} verified pre-action states; final frames verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    export(args.source,args.output)
