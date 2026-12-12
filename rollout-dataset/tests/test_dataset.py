import json
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import BlockType as B
from goals import GOALS, detect_goal_events, feasible_goals
from generate import save_states, restore_state, state_hash, actions_match_goal
from observation import symbolic, render

@pytest.fixture(scope='module')
def env_state():
    env=make_craftax_env_from_name('Craftax-Classic-Symbolic-v1',auto_reset=False)
    _,state=env.reset(jax.random.PRNGKey(4),env.default_params)
    return env,state

@pytest.mark.parametrize('index,name',[(i,n) for i,n in enumerate(('wood','sapling','stone','coal','iron','diamond'))]+[(15+i,n) for i,n in enumerate(('wood_pickaxe','wood_sword','stone_pickaxe','stone_sword','iron_pickaxe','iron_sword'))])
def test_inventory_detectors(env_state,index,name):
    _,s=env_state; s=s.replace(achievements=jnp.ones_like(s.achievements))
    b=s.replace(inventory=s.inventory.replace(**{name:getattr(s.inventory,name)+1}))
    assert bool(detect_goal_events(s,b)[index])
    assert not bool(detect_goal_events(s,s)[index])

@pytest.mark.parametrize('index,block',[(11,B.CRAFTING_TABLE),(12,B.FURNACE),(13,B.PLANT),(14,B.STONE)])
def test_place_detectors(env_state,index,block):
    _,s=env_state; a=s.replace(map=jnp.full_like(s.map,B.GRASS.value)); b=a.replace(map=a.map.at[0,0].set(block.value))
    if block == B.PLANT: a=a.replace(inventory=a.inventory.replace(sapling=1))
    assert bool(detect_goal_events(a,b)[index])

@pytest.mark.parametrize('index,name',[(7,'cows'),(9,'zombies'),(10,'skeletons')])
def test_kills(env_state,index,name):
    _,s=env_state; mob=getattr(s,name).replace(mask=getattr(s,name).mask.at[0].set(True),health=getattr(s,name).health.at[0].set(1))
    a=s.replace(**{name:mob}); b=a.replace(**{name:mob.replace(health=mob.health.at[0].set(0),mask=mob.mask.at[0].set(False))})
    assert bool(detect_goal_events(a,b)[index])

def test_other_detectors(env_state):
    _,s=env_state
    assert bool(detect_goal_events(s,s.replace(player_drink=s.player_drink+1))[6])
    a=s.replace(map=jnp.full_like(s.map,B.GRASS.value).at[0,0].set(B.RIPE_PLANT.value)); b=a.replace(map=a.map.at[0,0].set(B.GRASS.value))
    assert bool(detect_goal_events(a,b)[8])
    assert bool(detect_goal_events(s.replace(is_sleeping=True),s.replace(is_sleeping=False))[21])

def test_feasibility(env_state):
    _,s=env_state; p=np.asarray(s.player_position); m=jnp.full_like(s.map,B.GRASS.value).at[p[0],p[1]+1].set(B.TREE.value)
    s=s.replace(map=m,inventory=s.inventory.replace(wood=0,wood_pickaxe=0))
    feasible=np.asarray(feasible_goals(s)); assert feasible[0] and not feasible[2] and not feasible[11]

def test_restore_and_determinism(env_state,tmp_path):
    env,s=env_state; keys=jax.random.split(jax.random.PRNGKey(42),3); actions=[1,2,5]
    def replay(start):
        state=start
        for k,a in zip(keys,actions): _,state,_,_,_=env.step(k,state,a,env.default_params)
        return state
    save_states(tmp_path/'s.npz',{'s0':s}); restored=restore_state(tmp_path/'s.npz','s0',s)
    assert state_hash(s)==state_hash(restored)
    assert state_hash(replay(s))==state_hash(replay(restored))
    assert np.array_equal(detect_goal_events(s,replay(s)),detect_goal_events(restored,replay(restored)))
    assert json.loads(json.dumps(symbolic(s)))['map_ids'] == symbolic(s)['map_ids']
    assert 'FACING:' in render(symbolic(s))

def test_generated_dataset_replay_and_schema(tmp_path):
    from generate import Config, run
    from pathlib import Path
    from collections import Counter
    checkpoint=Path(__file__).resolve().parents[2] / 'craftax-ReMDM-planner/checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M'
    if not checkpoint.exists(): pytest.skip('PPO-RNN checkpoint unavailable')
    first=tmp_path/'first'; second=tmp_path/'second'
    options=dict(base_steps=120,branch_rollouts=16,branch_steps=20,trigger_interval=20)
    run(Config(out=str(first),**options)); run(Config(out=str(second),**options))
    data=(first/'records.jsonl').read_text()
    assert data == (second/'records.jsonl').read_text()
    records=[json.loads(line) for line in data.splitlines()]
    assert records
    assert min(Counter(r['branch_id'] for r in records).values()) >= 2
    for i, record in enumerate(records):
        for other in records[i+1:]:
            if record['state_id'] != other['state_id']: continue
            overlap=min(record['num_steps'], other['num_steps'])
            assert record['rng_info']['step_keys'][:overlap] == other['rng_info']['step_keys'][:overlap]
            for step_index in range(overlap):
                if record['actions'][step_index] != other['actions'][step_index]: break
                assert record['observations'][step_index+1] == other['observations'][step_index+1]
    env=make_craftax_env_from_name('Craftax-Classic-Symbolic-v1',auto_reset=False); params=env.default_params
    _,template=env.reset(jax.random.PRNGKey(0),params)
    step=jax.jit(env.step)
    required={'branch_id','state_id','parent_state_id','goal_id','instruction_templates','actions','rewards','num_steps','inventory_before','inventory_after','feasible_goals_at_branch','base_step','master_seed','rng_info','observations','final_state_hash'}
    for record in records:
        assert required <= record.keys()
        assert len(record['actions']) == len(record['rewards']) == record['num_steps']
        assert actions_match_goal(record['actions'], record['goal_id'])
        assert len(record['observations']) == record['num_steps']+1
        state=restore_state(first/'states.npz',record['state_id'],template)
        for action,key in zip(record['actions'],record['rng_info']['step_keys']):
            prev=state
            _,state,_,_,_=step(jnp.asarray(key,dtype=jnp.uint32),state,action,params)
        assert state_hash(state)==record['final_state_hash']
        assert bool(detect_goal_events(prev,state)[[g.id for g in GOALS].index(record['goal_id'])])


def test_actions_match_goal():
    assert actions_match_goal([1, 3, 5], 'collect_wood')
    assert not actions_match_goal([5, 1, 5], 'collect_wood')
    assert not actions_match_goal([8, 5], 'collect_wood')
    assert not actions_match_goal([1, 8], 'collect_wood')
    assert actions_match_goal([1, 8], 'place_table')
    assert not actions_match_goal([], 'place_table')
