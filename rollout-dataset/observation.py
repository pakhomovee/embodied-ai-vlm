"""Human-readable and structured observations from a Classic state."""
import numpy as np
from craftax.craftax_classic.constants import BlockType, DIRECTIONS

LETTERS={0:'X',1:'X',2:'G',3:'W',4:'S',5:'T',6:'P',7:'P',8:'C',9:'I',10:'D',11:'B',12:'F',13:'A',14:'L',15:'p',16:'r'}

def symbolic(s):
    pos=np.asarray(s.player_position); world=np.asarray(s.map); grid=np.ones((7,9),dtype=int)
    for i in range(7):
        for j in range(9):
            x,y=pos+[i-3,j-4]
            if 0<=x<world.shape[0] and 0<=y<world.shape[1]: grid[i,j]=world[x,y]
    mobs={}
    for name in ('cows','zombies','skeletons','arrows'):
        m=getattr(s,name); mobs[name]=[list(map(int,p-pos)) for p,mask in zip(np.asarray(m.position),np.asarray(m.mask)) if mask and abs(p[0]-pos[0])<=3 and abs(p[1]-pos[1])<=4]
    inv={k:int(np.asarray(getattr(s.inventory,k))) for k in s.inventory.__dataclass_fields__}
    return {'map_ids':grid.tolist(),'mob_positions':mobs,'inventory':inv,'direction':int(s.player_direction),'stats':{k:int(np.asarray(getattr(s,'player_'+k))) for k in ('health','food','drink','energy')},'sleeping':bool(s.is_sleeping)}

def render(o):
    grid=np.array(o['map_ids']); chars=[[LETTERS[int(v)] for v in row] for row in grid]; nearby=[]
    for i in range(7):
        for j in range(9):
            v=int(grid[i,j]); d=abs(i-3)+abs(j-4)
            if d and v not in (0,1,2,7,13): nearby.append((d,BlockType(v).name.lower(),i-3,j-4))
    for name,letter in [('cows','O'),('zombies','Z'),('skeletons','K'),('arrows','*')]:
        for x,y in o['mob_positions'][name]:
            chars[x+3][y+4]=letter; nearby.append((abs(x)+abs(y),name,x,y))
    direction=o['direction']; chars[3][4]={1:'<',2:'>',3:'^',4:'v'}.get(direction,'^')
    delta=np.asarray(DIRECTIONS[direction]); facing=int(grid[3+delta[0],4+delta[1]])
    lines=[' '.join(row) for row in chars]
    lines += [f"NEAR: {name}: {abs(x)} {'up' if x<0 else 'down'}, {abs(y)} {'left' if y<0 else 'right'}" for _,name,x,y in sorted(nearby)]
    lines += ['FACING: '+BlockType(facing).name.lower(), 'STATS: '+', '.join(f'{k}={v}' for k,v in o['stats'].items())+'  INV: '+', '.join(f'{k}={v}' for k,v in o['inventory'].items())]
    return '\n'.join(lines)
