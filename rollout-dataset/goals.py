"""Goal definitions and JAX-compatible transition detectors."""
from dataclasses import dataclass
import jax.numpy as jnp
from craftax.craftax_classic.constants import BlockType as B

@dataclass(frozen=True)
class Goal:
    id: str
    target: str | None
    requirements: tuple = ()
    station: int | None = None
    @property
    def templates(self):
        return [self.id.replace('_', ' ').capitalize() + '.']

GOALS = (
 Goal('collect_wood','TREE'), Goal('collect_sapling','GRASS'),
 Goal('collect_stone','STONE',(('wood_pickaxe',1),)), Goal('collect_coal','COAL',(('wood_pickaxe',1),)),
 Goal('collect_iron','IRON',(('stone_pickaxe',1),)), Goal('collect_diamond','DIAMOND',(('iron_pickaxe',1),)),
 Goal('collect_drink','WATER'), Goal('eat_cow','cows'), Goal('eat_plant','RIPE_PLANT'),
 Goal('defeat_zombie','zombies'), Goal('defeat_skeleton','skeletons'),
 Goal('place_table',None,(('wood',2),)), Goal('place_furnace',None,(('stone',1),)),
 Goal('place_plant',None,(('sapling',1),)), Goal('place_stone',None,(('stone',1),)),
 Goal('make_wood_pickaxe',None,(('wood',1),),B.CRAFTING_TABLE.value),
 Goal('make_wood_sword',None,(('wood',1),),B.CRAFTING_TABLE.value),
 Goal('make_stone_pickaxe',None,(('wood',1),('stone',1)),B.CRAFTING_TABLE.value),
 Goal('make_stone_sword',None,(('wood',1),('stone',1)),B.CRAFTING_TABLE.value),
 Goal('make_iron_pickaxe',None,(('wood',1),('stone',1),('iron',1),('coal',1)),B.FURNACE.value),
 Goal('make_iron_sword',None,(('wood',1),('stone',1),('iron',1),('coal',1)),B.FURNACE.value),
 Goal('wake_up',None),
)

def detect_goal_events(a,b):
    inv=lambda name: getattr(b.inventory,name)>getattr(a.inventory,name)
    killed=lambda name: jnp.any(getattr(a,name).mask & (getattr(b,name).health <= 0) & (getattr(b,name).health < getattr(a,name).health))
    placed=lambda block: jnp.sum(b.map==block)>jnp.sum(a.map==block)
    # Food/drink may be full; the underlying transition cannot reveal those events.
    return jnp.stack([inv('wood'),inv('sapling'),inv('stone'),inv('coal'),inv('iron'),inv('diamond'),
      b.player_drink>a.player_drink,killed('cows'),jnp.any((a.map==B.RIPE_PLANT.value)&(b.map!=B.RIPE_PLANT.value)) & (b.player_food>=a.player_food),
      killed('zombies'),killed('skeletons'),placed(B.CRAFTING_TABLE.value),placed(B.FURNACE.value),
      placed(B.PLANT.value) & (b.inventory.sapling<a.inventory.sapling),placed(B.STONE.value),inv('wood_pickaxe'),inv('wood_sword'),inv('stone_pickaxe'),inv('stone_sword'),inv('iron_pickaxe'),inv('iron_sword'),a.is_sleeping & ~b.is_sleeping])

def feasible_goals(state, radius=6):
    h,w=state.map.shape
    x=jnp.arange(h)[:,None]-state.player_position[0]; y=jnp.arange(w)[None,:]-state.player_position[1]
    visible=(jnp.abs(x)<=3)&(jnp.abs(y)<=4)&(jnp.abs(x)+jnp.abs(y)<=radius)
    adjacent=(jnp.abs(x)<=1)&(jnp.abs(y)<=1)&((x!=0)|(y!=0))
    results=[]
    for goal in GOALS:
        ok=jnp.array(True)
        for name,n in goal.requirements: ok=ok & (getattr(state.inventory,name)>=n)
        if goal.station is not None: ok=ok & jnp.any(adjacent & (state.map==goal.station))
        if goal.id.startswith('make_iron_'): ok=ok & jnp.any(adjacent & (state.map==B.CRAFTING_TABLE.value))
        if goal.target in ('cows','zombies','skeletons'):
            mobs=getattr(state,goal.target); d=mobs.position-state.player_position
            ok=ok & jnp.any(mobs.mask & (jnp.abs(d[:,0])<=3)&(jnp.abs(d[:,1])<=4)&(jnp.abs(d).sum(axis=1)<=radius))
        elif goal.target: ok=ok & jnp.any(visible & (state.map==getattr(B,goal.target).value))
        if goal.id=='wake_up': ok=ok & state.is_sleeping
        results.append(ok)
    return jnp.stack(results)
