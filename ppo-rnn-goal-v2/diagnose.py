"""Reconstruct the saved split and compare neutral and conditioned losses."""
import gc
import json
from collections import Counter
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from data import GOAL_IDS, live_groups, rollouts, training_examples
from policy import GoalPolicy
from train import Config

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics'
metrics = json.loads((OUT / 'metrics.json').read_text())
config = Config()
rounds = len(metrics['rounds'])
held = set(metrics['held_out_episodes'])
env, expert = rollouts.load_expert(config.rollout)
policy = GoalPolicy(expert, env.num_actions, config.architecture, config.dropout)
params = policy.load_adapter(OUT / 'adapter.msgpack')
base, branches = rollouts.build_rollouts(config.rollout, env, expert)

def collect(ids, label):
    groups = []
    for i, episode in enumerate(ids, 1):
        groups.extend(live_groups(config.rollout, base, branches, [episode]))
        print(f'{label}: {i}/{len(ids)} episodes, {len(groups)} groups', flush=True)
    return groups

train_ids = [i for i in range(rounds * config.live_episodes_per_round) if i not in held]
training = collect(train_ids, 'train')
validation = collect(sorted(held), 'validation')

def coverage(groups):
    branch_counts = Counter(); action_counts = Counter()
    for group in groups:
        for branch in group.branches:
            branch_counts[int(branch.goal)+1] += 1
            action_counts[int(branch.goal)+1] += len(branch.actions)
    return {'episodes_with_groups': len({g.episode for g in groups}), 'groups': len(groups), 'branches': sum(branch_counts.values()), 'actions': sum(action_counts.values()), 'branches_by_goal': dict(branch_counts), 'actions_by_goal': dict(action_counts)}

train_cov, val_cov = coverage(training), coverage(validation)
print('coverage', json.dumps({'train':train_cov, 'validation':val_cov}), flush=True)
train_examples, train_pairs = training_examples(training, policy)
frequency = np.bincount(np.asarray(train_examples.actions), minlength=env.num_actions).astype(float)
frequency = np.maximum(frequency / frequency.sum(), 1e-12)
del training, train_pairs
gc.collect()
val_examples, val_pairs = training_examples(validation, policy)
print(f'Encoded validation: {len(val_examples.actions)} actions, {len(val_pairs.actions)} pairs', flush=True)
actions = np.asarray(val_examples.actions); goal_ids = np.asarray(val_examples.goals)
base_logits = np.asarray(val_examples.logits)
conditioned = []
for start in range(0, len(actions), 512):
    e = val_examples.take(np.arange(start, min(start+512, len(actions))))
    conditioned.append(np.asarray(policy.adapter.apply(params, e.hidden, e.actor_hidden, e.logits, e.goals)))
conditioned = np.concatenate(conditioned)
base_ce = np.asarray(optax.softmax_cross_entropy_with_integer_labels(jnp.asarray(base_logits), jnp.asarray(actions)))
cond_ce = np.asarray(optax.softmax_cross_entropy_with_integer_labels(jnp.asarray(conditioned), jnp.asarray(actions)))
w = frequency[actions] ** (-config.alpha)
base_prob = np.asarray(jax.nn.softmax(jnp.asarray(base_logits)))[np.arange(len(actions)),actions]
w *= (1-base_prob)**config.beta
w = np.minimum(w / w.mean(), config.weight_clip)
# Equal goal mass as in the sampler, and the same weighted-loss ratio.
for g in np.unique(goal_ids):
    w[goal_ids == g] /= np.sum(goal_ids == g)
def loss(x, weights): return float(np.sum(x*weights)/np.sum(weights))
per_goal = {}
for g in np.unique(goal_ids):
    mask = goal_ids == g
    per_goal[str(g)] = {'actions':int(mask.sum()), 'neutral_loss':loss(base_ce[mask],w[mask]), 'conditioned_loss':loss(cond_ce[mask],w[mask])}
result = {'checkpoint_round':rounds, 'goal_ids':GOAL_IDS, 'train':train_cov, 'validation':val_cov, 'validation_pairs':len(val_pairs.actions), 'goal_balanced_weighted_neutral_loss':loss(base_ce,w), 'goal_balanced_weighted_conditioned_loss':loss(cond_ce,w), 'unweighted_neutral_loss':float(base_ce.mean()), 'unweighted_conditioned_loss':float(cond_ce.mean()), 'per_goal':per_goal}
(OUT / 'report.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
