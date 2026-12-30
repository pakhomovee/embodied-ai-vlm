"""Replay previously saved commands on free-space CPU arms without rendering.

No policy actions, demonstrations, new training inputs, test gains or task outcomes
are used to choose feedback parameters. Compare only the measured joint trace.
"""
import os
from pathlib import Path
import numpy as np
from correction.reference import FreeArms,config
from correction.compensation import Reference,Align
from scripts.common import ROOT,read,write,TASKS,digest

def replay(q,u,profile,client=None):
    sim=FreeArms(q[0],profile)
    result=[sim.pose()]
    if client:np.testing.assert_array_equal(result[0],client.reset(q[0]))
    for command in u:
        result.append(sim.next(command))
        if client:np.testing.assert_array_equal(result[-1],client.next(command))
    return np.asarray(result)
def estimate_only(ref,q):
    # Compare the two residual estimates on the identical, uncorrected
    # command stream. Do not feed the estimates back into the trace.
    e=Align(q[0,:,:5])
    c=np.stack([e.update(p,x[:,:5]) for p,x in zip(ref[1:],q[1:],strict=True)])
    return float(np.mean(np.abs(c[5:])))

def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not any(x.startswith(('dri','nvidia')) for x in os.listdir('/dev'))
    output=[]
    initial=digest(ROOT/'init/initialized.pt')
    for mode in ['stock','learned']:
        for task in TASKS:
            st,substeps=config(task)
            profile=task
            old='sort' if task=='sort' else 'lift'
            for idx,path in enumerate(sorted((ROOT/'validation'/f'{mode}-0000').glob(f'{task}-*.npz'))):
                rec=read(path.with_suffix('.json'))
                assert rec['actor_index']==0 and rec['sha256']==initial and rec['correction']==False
                # Fixed initial 24 control intervals, before examining outcomes.
                with np.load(path,allow_pickle=False) as z:
                    q=z['q'][:25].reshape(25,-1,6)
                    u=z['action'][:24].reshape(24,-1,6)
                client=Reference(profile) if idx==0 and mode=='stock' else None
                try:
                    ref=replay(q,u,profile,client)
                finally:
                    if client:client.close()
                prior=ref if old==profile else replay(q,u,old)
                x=u[:,:,:5]-q[:-1,:,:5]
                delta=np.diff(q[:,:,:5],axis=0)
                frac=float(np.sum(x*delta)/np.sum(x*x))
                mae=lambda a:float(abs(a[1:]-q[1:,:,:5]).mean())
                output.append(dict(mode=mode,task=task,case=rec['case'],initial=initial,steps=len(u),
                    stiffness=st.arm.stiffness,damping=st.arm.damping,gap_fraction=frac,
                    previous_mae_deg=mae(prior),corrected_mae_deg=mae(ref),
                    previous_proposed_deg=estimate_only(prior,q),corrected_proposed_deg=estimate_only(ref,q)))
            rows=[r for r in output if r['task']==task and r['mode']==mode]
            print(mode,task,len(rows),'Kp',st.arm.stiffness,'Kd',st.arm.damping,
                  *[round(float(np.mean([r[k] for r in rows])),4) for k in ('gap_fraction','previous_mae_deg','corrected_mae_deg','previous_proposed_deg','corrected_proposed_deg')])
    assert len(output)==22
    write(ROOT/'reports/reference-audit.json',dict(episodes=output,device='CPU',new_policy_rollouts=0))
if __name__=='__main__':main()
