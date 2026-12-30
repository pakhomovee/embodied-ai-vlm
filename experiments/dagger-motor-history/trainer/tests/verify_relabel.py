"""Independently check the frozen inputs, teacher and compensation before training."""
import csv
from collections import Counter
import numpy as np
import torch
from scripts.common import CODE,ROOT,ROLLOUT_ROOT,FORK_SHA,block,read,write,digest,model_for_round
from scripts.train import get_pools
from scripts.results import checked
from so101.trainer.parallel import _targets

def verify():
    report=read(ROOT/'reports/relabel-0010.json')
    # This is a forensic check of the original run, including its fixed shortlist.
    original=read(CODE.parent/'provenance/canonical.json')
    assert report['script']==original['code']['scripts/relabel.py']
    assert report['parent']==FORK_SHA and report['totals']['windows']==12000
    assert checked(9,verify_file=True)[0]['total']==8  # Canonical follower-calibrated-v1. The former wrapper scored 6.
    pools=get_pools(10,range(5))
    assert [len(p.rows) for p in pools]==[4000]*3
    net,_=model_for_round(9,'cpu')
    cap=_targets().slew[:5]
    low,high=_targets().lower[:5],_targets().upper[:5]
    lookup=CODE.parent/'audit/lift-followup.csv'
    with lookup.open() as f:
        cases={(int(v['seed']),int(v['step'])):v for v in csv.DictReader(f)}
    assert len(cases)==590
    n=Counter()
    max_loss=0.
    for bi in range(5):
        dest=block(10,bi)
        src=ROLLOUT_ROOT/'buffer/round-0010'/dest.name
        m=read(dest/'manifest.json')
        assert digest(dest/'manifest.json')==report['manifests'][bi]
        assert digest(src/'manifest.json')==m['source_manifest_sha256']
        for row,old in zip(m['episodes'],read(src/'manifest.json')['episodes'],strict=True):
            assert (row['source_sha256'],row['file'],row['decisions'])==(old['sha256'],old['file'],old['decisions'])
            f=dest/row['file']
            g=src/row['file']
            x=np.load(f,allow_pickle=False)
            y=np.load(g,allow_pickle=False)
            for field in x.dtype.names:
                if field not in ('target','mask'):assert np.array_equal(x[field],y[field]),field
            assert digest(f.with_suffix('.npz'))==row['trace_sha256']
            with np.load(f.with_suffix('.npz'),allow_pickle=False) as z,np.load(g.with_suffix('.npz'),allow_pickle=False) as orig:
                for key in ('issued','commands','steps','observations','initial','a','b','reserved','categories','candidates'):
                    assert np.array_equal(z[key],orig[key]),key
                a,b,steps=z['a'],z['b'],z['steps']
                n['student_joint_steps_past_reported_cap']+=int((abs((z['issued'][steps,:,:5]-x['previous'])/a)>cap+.001).sum())
            lag=row['delay']
            desired=x['target'][:,lag:,:,:5]*a+b
            mask=x['mask'][:,lag:]
            for i,t in enumerate(steps):
                case=cases.pop((row['seed'],int(t)),None)
                if case:
                    assert lag==int(case['lag']) and abs(desired[i,0,0,3]-float(case['old_wrist']))<1e-5
                    assert x['mask'][i].sum()==int(case['old_n'])
                    n['recovery_cases_matched']+=1
            lo=np.maximum(np.maximum(low,a*low+b),x['limits'][0,...,0])
            hi=np.minimum(np.minimum(high,a*high+b),x['limits'][0,...,1])
            req=np.clip(desired-x['bias'][:,None],lo,hi)
            over=(abs((req[:,0]-x['previous'])/a)>cap+.001)
            n['required_first_commands_past_reported_cap']+=int(over[mask[:,0]].sum())
            pred=np.zeros_like(x['target'])
            pred[:,:30-lag,:,:5]=(req-b)/a
            batch={k:torch.from_numpy(x[k].copy()) for k in ('target','mask','limits','gain','cal_offset','bias','delay')}
            with torch.no_grad():
                error=net.execution_loss(torch.from_numpy(pred),batch)
            assert error.max()<1.e-6 and (error[~torch.tensor(mask[:,0])]==0).all()
            max_loss=max(float(error.max()),max_loss)
            n['episodes']+=1
            n['windows']+=len(x)
    assert n['windows']==12000 and n['episodes']==603 and not cases
    assert n['student_joint_steps_past_reported_cap']==9153 and n['required_first_commands_past_reported_cap']>0
    result=dict(n,max_normalized_error=max_loss,report_sha256=digest(ROOT/'reports/relabel-0010.json'),
                audit_sha256=digest(lookup),parent=FORK_SHA)
    write(ROOT/'reports/verified-0010.json',result)
    print(result)
if __name__=='__main__':verify()
