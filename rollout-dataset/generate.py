"""Generate contrastive Craftax rollouts with a pretrained PPO-RNN."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json
import sys
import hashlib
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Action
from goals import GOALS, detect_goal_events, feasible_goals
from observation import symbolic, render

ROOT = Path(__file__).resolve().parents[1] / 'craftax-ReMDM-planner'
sys.path[:0] = [str(ROOT), str(ROOT / 'Craftax_Baselines')]
from src.planners.ppo import load_ppo_agent

@dataclass
class Config:
    seed: int = 0
    num_base_episodes: int = 1
    out: str = 'data'
    checkpoint: str = str(ROOT / 'checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M')
    base_steps: int = 1000
    branch_rollouts: int = 64
    branch_steps: int = 60
    radius: int = 6
    trigger_interval: int = 50
    cap_per_goal: int = 1000
    temperature: float = 1.0
    # Multiplicative prior over PPO probabilities; movement and DO are favored.
    action_weights: tuple = (0.2,2.,2.,2.,2.,2.,0.2,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.)

@dataclass(frozen=True)
class Branch:
    goal: int
    actions: np.ndarray
    rewards: np.ndarray
    observations: jax.Array
    step_keys: np.ndarray
    next_states: object


@dataclass(frozen=True)
class BranchGroup:
    episode: int
    timestep: int
    state: object
    hidden: jax.Array
    feasible: np.ndarray
    reset_key: jax.Array
    branch_key: jax.Array
    branches: tuple[Branch, ...]


# Before the final action, allow only navigation and waiting. This also
# excludes failed interactions and attacks that do not produce goal events.
NAVIGATION_ACTIONS = {Action.NOOP.value, Action.LEFT.value, Action.RIGHT.value,
                      Action.UP.value, Action.DOWN.value}
GOAL_ACTIONS = {
    **{goal.id: {Action.DO.value} for goal in GOALS[:11]},
    **{goal.id: {getattr(Action, goal.id.upper()).value} for goal in GOALS[11:21]},
    'wake_up': NAVIGATION_ACTIONS | {Action.SLEEP.value},
}

def actions_match_goal(actions, goal_id):
    return (len(actions) > 0
            and all(int(action) in NAVIGATION_ACTIONS for action in actions[:-1])
            and int(actions[-1]) in GOAL_ACTIONS[goal_id])

def inventory(state):
    return {k:int(np.asarray(getattr(state.inventory,k))) for k in state.inventory.__dataclass_fields__}

def state_hash(state):
    h=hashlib.sha256()
    for x in jax.tree.leaves(state):
        a=np.asarray(x); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def save_states(path, states):
    arrays={}
    for sid,state in states.items():
        for i,leaf in enumerate(jax.tree.leaves(state)): arrays[f'{sid}_{i}']=np.asarray(leaf)
    np.savez_compressed(path,**arrays)

def restore_state(path, sid, template):
    leaves,tree=jax.tree.flatten(template)
    with np.load(path,allow_pickle=False) as data:
        return jax.tree.unflatten(tree,[jnp.asarray(data[f'{sid}_{i}']) for i in range(len(leaves))])

def load_expert(config):
    env = make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', auto_reset=False)
    params = env.default_params
    agent = load_ppo_agent(
        config.checkpoint, env.action_space(params).n, env.observation_space(params).shape[0],
        512, 'ppo_rnn', {'SEED': config.seed, 'LAYER_SIZE': 512}, num_envs=1,
    )
    return env, agent


def build_rollouts(config, env, agent):
    params = env.default_params
    weights=jnp.asarray(config.action_weights)
    def policy(obs,hidden,key,biased):
        hidden,pi,_=agent.network.apply(agent.params,hidden,(obs[None,...],jnp.zeros((1,obs.shape[0]),dtype=bool)))
        logits=pi.logits[0]/config.temperature + jnp.where(biased,jnp.log(weights),jnp.zeros_like(weights))
        actions=jax.vmap(jax.random.categorical)(key,logits)
        return actions,hidden
    def base_step(carry,_):
        obs,state,hidden,key,dead=carry
        key,ak,ek=jax.random.split(key,3)
        action,hidden2=policy(obs[None,:],hidden,jax.random.split(ak,1),False)
        obs2,s2,reward,done,_=env.step(ek,state,action[0],params)
        event=detect_goal_events(state,s2) & ~dead
        return (obs2,s2,hidden2,key,dead|done),(s2,obs2,hidden2,event,dead|done)
    base_scan=jax.jit(lambda carry:jax.lax.scan(base_step,carry,None,length=config.base_steps))
    def branch_scan(state,obs,hidden,key):
        k=config.branch_rollouts
        states=jax.tree.map(lambda x:jnp.broadcast_to(x,(k,)+x.shape),state)
        obss=jnp.broadcast_to(obs,(k,)+obs.shape); hs=jnp.broadcast_to(hidden,(k,hidden.shape[-1]))
        policy_key,env_key=jax.random.split(key)
        keys=jax.random.split(policy_key,k)
        def step(carry,_):
            states,obss,hs,keys,env_key,dead=carry
            splits=jax.vmap(lambda x:jax.random.split(x,2))(keys)
            env_key,step_key=jax.random.split(env_key)
            actions,hs2=policy(obss,hs,splits[:,1],True)
            obs2,s2,rewards,done,_=jax.vmap(env.step,in_axes=(None,0,0,None))(step_key,states,actions,params)
            events=jax.vmap(detect_goal_events)(states,s2) & ~dead[:,None]
            stepkeys=jnp.broadcast_to(step_key,(k,)+step_key.shape)
            return (s2,obs2,hs2,splits[:,0],env_key,dead|done),(actions,rewards,events,s2,stepkeys,obs2,dead|done)
        return jax.lax.scan(step,(states,obss,hs,keys,env_key,jnp.zeros(k,dtype=bool)),None,length=config.branch_steps)[1]
    def base_episode(episode):
        root = jax.random.fold_in(jax.random.PRNGKey(config.seed), episode)
        reset_key, base_key = jax.random.split(root)
        obs, state = env.reset(reset_key, params)
        _, trajectory = base_scan((obs, state, agent.init_hidden(1), base_key, jnp.array(False)))
        return root, reset_key, trajectory

    return base_episode, jax.jit(branch_scan)


def iter_branch_groups(config, base_episode, branches, episodes):
    """Yield native PPO observations and carry, or None for a discarded attempt."""
    counts = np.zeros(len(GOALS), dtype=int)
    for episode in episodes:
        root, reset_key, (states, observations, hiddens, events, dones) = base_episode(episode)
        for t in range(config.base_steps):
            if bool(dones[t]):
                break
            completed = np.asarray(events[t])
            periodic = config.trigger_interval > 0 and (t + 1) % config.trigger_interval == 0
            if not completed.any() and not periodic:
                continue
            start_state = jax.tree.map(lambda x: x[t], states)
            feasible = np.asarray(feasible_goals(start_state, config.radius)).copy()
            feasible[completed] = False
            if feasible.sum() < 2:
                continue
            branch_key = jax.random.fold_in(jax.random.fold_in(root, 12345), t)
            actions, rewards, detected, next_states, step_keys, next_obs, _ = branches(
                start_state, observations[t], hiddens[t, 0], branch_key,
            )
            actions, rewards, detected, step_keys = map(
                np.asarray, (actions, rewards, detected, step_keys),
            )
            best = {}
            for branch in range(config.branch_rollouts):
                event_steps = np.flatnonzero(detected[:, branch].any(axis=1))
                if not len(event_steps):
                    continue
                end = int(event_steps[0])
                ids = np.flatnonzero(detected[end, branch])
                # Simultaneous distinct events are ambiguous; do not invent an ordering.
                if len(ids) != 1:
                    continue
                goal = int(ids[0])
                if not feasible[goal] or counts[goal] >= config.cap_per_goal:
                    continue
                if not actions_match_goal(actions[:end+1, branch], GOALS[goal].id):
                    continue
                if goal not in best or end < best[goal][0]:
                    best[goal] = (end, branch)
            if len(best) < 2:
                yield None
                continue
            selected = []
            for goal, (end, branch) in best.items():
                counts[goal] += 1
                selected.append(Branch(
                    goal, actions[:end+1, branch], rewards[:end+1, branch],
                    jnp.concatenate((observations[t:t+1], next_obs[:end+1, branch])),
                    step_keys[:end+1, branch],
                    jax.tree.map(lambda x: x[:end+1, branch], next_states),
                ))
            yield BranchGroup(episode, t, start_state, hiddens[t, 0], feasible, reset_key,
                              branch_key, tuple(selected))


def run(config):
    out=Path(config.out); out.mkdir(parents=True,exist_ok=True)
    env, agent = load_expert(config)
    base_episode, branches = build_rollouts(config, env, agent)
    counts={g.id:0 for g in GOALS}; sizes=[]; lengths=[]; attempts=0; checkpoints={}; records=[]
    for group in iter_branch_groups(config, base_episode, branches, range(config.num_base_episodes)):
        attempts += 1
        if group is None:
            continue
        sid = f's{group.episode}_{group.timestep}'
        checkpoints[sid] = group.state
        sizes.append(len(group.branches))
        for branch in group.branches:
            goal = GOALS[branch.goal]
            steps = len(branch.actions)
            counts[goal.id] += 1
            lengths.append(steps)
            endstate = jax.tree.map(lambda x: x[-1], branch.next_states)
            snapshots = [symbolic(group.state)] + [
                symbolic(jax.tree.map(lambda x: x[i], branch.next_states))
                for i in range(steps)
            ]
            records.append(dict(
                branch_id=sid, state_id=sid, parent_state_id=None, goal_id=goal.id,
                instruction_templates=goal.templates, actions=branch.actions.tolist(),
                rewards=branch.rewards.tolist(), num_steps=steps,
                inventory_before=inventory(group.state), inventory_after=inventory(endstate),
                feasible_goals_at_branch=[GOALS[i].id for i in np.flatnonzero(group.feasible)],
                base_step=group.timestep+1, master_seed=config.seed,
                rng_info={
                    'episode': group.episode,
                    'reset_key': np.asarray(group.reset_key).tolist(),
                    'branch_key': np.asarray(group.branch_key).tolist(),
                    'step_keys': branch.step_keys.tolist(),
                },
                final_state_hash=state_hash(endstate),
                observations=[dict(symbolic=x, text=render(x)) for x in snapshots],
            ))
    save_states(out/'states.npz',checkpoints)
    with (out/'records.jsonl').open('w') as f:
        for record in records: f.write(json.dumps(record)+'\n')
    stats={'counts_per_goal':counts,'branch_size_distribution':{str(n):sizes.count(n) for n in sorted(set(sizes))},'average_steps_to_goal':float(np.mean(lengths)) if lengths else None,'fraction_branches_discarded':(attempts-len(sizes))/attempts if attempts else None,'branch_attempts':attempts,'config':asdict(config)}
    (out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n'); print(json.dumps(stats,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=0); p.add_argument('--num_base_episodes',type=int,default=1); p.add_argument('--out',default='data'); args=p.parse_args(); run(Config(**vars(args)))
