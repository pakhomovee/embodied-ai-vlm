"""Disposable, physics-only unit checks. No camera capture, training windows or policy actions."""
import os
import numpy as np
from so101.trainer.parallel import setup,_targets,EXPERTS,STRIDE,_branch,_teacher,_expert_anchor
from so101.data.expert_bc import initial_command,feasible_command
from so101.trainer.motor import Execution,disable_builtin_queue,reconstruct
from so101.expert.branches import branch_state,_score_snapshot,_check_boundary,_replay_angles,_replay_physics
from scripts.common import write,ROOT,TASKS
from so101.trainer.motor import draw
print('threads',len(os.listdir('/proc/self/task')))
def test(t,d):
    n=2 if t=='sort' else 1
    seed=next(s for s in range(47100000,47100100) if draw(s,n,'stress',1)[0]==d)
    e,a,b,_=setup(t,seed,physics=True,profile='mixed_v6',station_setup='ta_refined')
    disable_builtin_queue(e)
    obs,_=e.reset(seed=seed)
    assert e.pending_targets is None
    initial=np.stack(list(obs['state'].values()))
    ex=Execution(seed,'stress',np.stack([x.limits for x in e.drives.values()]),initial,24)
    targets=_targets(); previous=initial_command(initial,targets,a,b)
    cmds=[];states=[];scores=[]
    for i in range(24):
        states.append(branch_state(e));scores.append(_score_snapshot(e))
        # Constant requested pose exercises the initial delay queue and clipping.
        signal=ex.apply(i,previous)
        info=e.step(signal.ravel())[-1]
        cmds.append(info['applied_action'])
    cmds=np.array(cmds,dtype=np.float32)
    delay,prefix=reconstruct(ex.summary(),ex.issued,cmds)
    assert delay==d
    e.reset(seed=seed)
    angles=_replay_angles(e,cmds)
    idx=0
    for tick in [0,5,10,20]:
        _replay_physics(e,cmds[idx:tick],scores[tick],angles=angles[idx:tick])
        e.steps=tick;e.physics_ticks=tick*e.substeps;idx=tick
        _check_boundary(e,seed,tick,states[tick])
        arrays=[np.zeros((30,n,5),np.float32),np.zeros((30,n),bool),np.full((30,n),'',dtype='<U12'),np.zeros(30,bool)]
        prev=ex.issued[tick-1] if tick else previous
        expert=EXPERTS[t](targets,binary_gripper=True)
        first=_branch(e,expert,prev,a,b,*arrays,prefix[tick:tick+delay])
        assert arrays[-1][0] and np.isfinite(arrays[0]).all()
        _check_boundary(e,seed,tick,states[tick])
    e.close()
    print(t,d,seed,'exact prefixes & 4 expert forks passed',flush=True)
if __name__=='__main__':
    assert len(os.listdir('/proc/self/task'))==1
    for t in TASKS:
        for d in [0,4]:test(t,d)
    write(ROOT/'reports/branch-test.json',dict(passed=True,examples=24,stored_examples=0))
