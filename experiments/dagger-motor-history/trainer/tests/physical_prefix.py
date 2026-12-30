"""In-memory device checks on deterministic joint sweeps, with no cameras or policy."""
import numpy as np
from so101.trainer.parallel import setup,_targets,EXPERTS,STRIDE,_branch,_expert_anchor,arm_phases
from so101.data.expert_bc import initial_command,feasible_command,student_command
from so101.data import domain
from so101.trainer.motor import Execution,disable_builtin_queue,reconstruct
from so101.expert.branches import branch_state,_score_snapshot,_check_boundary,_replay_angles,_replay_physics
from scripts.common import write,ROOT,TASKS
from so101.trainer.motor import draw
import os
def check(t,seed,condition):
    count=80
    n=2 if t=='sort' else 1
    e,a,b,offsets=setup(t,seed,physics=True,profile='mixed_v6',station_setup='ta_refined')
    disable_builtin_queue(e)
    obs,_=e.reset(seed=seed)
    detail=domain.manifest(e.config,e.domain,a,b,offsets)
    assert detail['front_model']=='console-70b41d3' and detail['ranges_version']==6 and detail['latency']==0
    assert e.pending_targets is None
    initial=np.stack(list(obs['state'].values()))
    ex=Execution(seed,condition,np.stack([x.limits for x in e.drives.values()]),initial,count)
    targets=_targets(); previous=initial_command(initial,targets,a,b)
    cmds=[];states={};scores={};refs={};phases={};anchors={}
    expert=EXPERTS[t](targets,binary_gripper=True)
    tests=(0,5,10,20,40,55,75)
    for i in range(count):
        start=_expert_anchor(e,previous,targets,a,b)
        q=expert.act(e,start.ravel()).reshape(-1,6)
        if i in tests:
            states[i]=branch_state(e);scores[i]=_score_snapshot(e)
            phases[i]=arm_phases(expert,e.arms)
            refs[i]=feasible_command(q,start,targets,a,b)
            anchors[i]=previous.copy()
        # A slow, small oscillator testing the joint frame and changes of direction.
        requested=initial.copy()
        requested[:,:5]+=np.array([5.,8.,-8.,-5.,8.])*(1.-np.cos(i*.09))
        command=student_command(requested,previous,targets,a,b)
        driven=ex.apply(i,command)
        info=e.step(driven.ravel())[-1]
        cmds.append(info['applied_action'])
        previous=ex.issued[i].copy()
        if e.done:break
    cmds=np.array(cmds,dtype=np.float32)
    delay,prefix=reconstruct(ex.summary(),ex.issued[:len(cmds)],cmds)
    e.reset(seed=seed)
    angles=_replay_angles(e,cmds)
    idx=0
    for tick in states:
        _replay_physics(e,cmds[idx:tick],scores[tick],angles=angles[idx:tick])
        e.steps=tick;e.physics_ticks=tick*e.substeps;idx=tick
        _check_boundary(e,seed,tick,states[tick])
        arrays=[np.zeros((30,n,5),np.float32),np.zeros((30,n),bool),np.full((30,n),'',dtype='<U12'),np.zeros(30,bool)]
        prev=anchors[tick]
        teacher=EXPERTS[t](targets,binary_gripper=True)
        first=_branch(e,teacher,prev,a,b,*arrays,prefix[tick:tick+delay])
        assert arrays[-1][0] and np.isfinite(arrays[0]).all()
        np.testing.assert_array_equal(first,refs[tick])
        np.testing.assert_array_equal(arrays[2][0],phases[tick])
        _check_boundary(e,seed,tick,states[tick])
    e.close()
    return len(states),ex.hits,delay

if __name__=='__main__':
    assert len(os.listdir('/proc/self/task'))==1
    records=[]
    for t in TASKS:
        for i,tier in enumerate(domain.TIERS):
            n=2 if t=='sort' else 1
            delay=i
            first=78100000+TASKS.index(t)*100000
            seed=next(s for s in range(first,first+1000) if domain.tier(s,'mixed_v6')==tier and draw(s,n,'stress',1)[0]==delay)
            cases,hits,lag=check(t,seed,'stress')
            print(t,tier,seed,cases,hits,lag,flush=True)
            assert lag==delay
            records.append(dict(task=t,tier=tier,seed=seed,cases=cases,clipped=hits,lag=lag))
    write(ROOT/'reports'/'sweeps.json',dict(checks=sum(z['cases'] for z in records),details=records,collection=False))
