"""Read only finalized rollouts. Compare each first arm target with and without the old rate constraint."""
import argparse
from pathlib import Path
import numpy as np
import yaml
from scripts.common import ROOT, CODE, RUN, block, read, write, digest, ckpt
cfg=yaml.safe_load((CODE/'configs/training.yaml').read_text())['targets']
low,high,rate=(np.asarray(cfg[k][:5],np.float32) for k in ('lower','upper','slew'))
def stats(r):
    valid=attempts=episodes=windows=0
    blocks=[]
    counts={k:np.zeros(5,dtype=int) for k in ('teacher_above_old_limit','student_above_old_limit','impossible_capped','impossible_uncapped')}
    largest=np.zeros(5)
    source=digest(ckpt(r-1))
    for b in range(5):
        folder=block(r,b)
        if not (folder/'manifest.json').exists():continue
        m=read(folder/'manifest.json')
        assert m['run']==RUN and m['parent']==source
        blocks.append(b)
        for z in m['episodes']:
            p=folder/z['file']
            x=np.load(p,allow_pickle=False)
            episodes+=1
            windows+=len(x)
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as rec:
                issued=rec['issued'][:,:,:5]
                t=rec['steps']
                old=np.concatenate([rec['initial'][None,:,:5],issued])
                np.testing.assert_array_equal(old[t],x['previous'])
                student=issued[t]
                assert (issued>=x['limits'][0,...,0]-.001).all()
                assert (issued<=x['limits'][0,...,1]+.001).all()
            prev,gain,offset,bias=(x[k] for k in ('previous','gain','cal_offset','bias'))
            teacher=x['target'][:,0,:,:5]*gain+offset
            attempts+=len(x)*prev.shape[1]
            teacher_delta=np.abs((teacher-prev)/gain)
            student_delta=np.abs((student-prev)/gain)
            counts['teacher_above_old_limit']+=(teacher_delta>rate+.001).sum((0,1))
            counts['student_above_old_limit']+=(student_delta>rate+.001).sum((0,1))
            largest=np.maximum(largest,student_delta.max((0,1)))
            ix=(np.arange(len(x)),x['delay'])
            target=x['target'][ix][...,:5]*gain+offset
            ok=x['mask'][ix]
            valid+=ok.sum().item()*prev.shape[1]
            lo,hi=x['limits'][...,0],x['limits'][...,1]
            lower=np.maximum(np.maximum(lo,low),low*gain+offset)
            upper=np.minimum(np.minimum(hi,high),high*gain+offset)
            for label,delta in [('capped',rate*gain),('uncapped',np.inf)]:
                left=np.maximum(lower,prev-delta)
                right=np.minimum(upper,prev+delta)
                assert (left<=right+.001).all()
                left=np.clip(left+bias,lo,hi)
                right=np.clip(right+bias,lo,hi)
                gap=np.abs(target-np.clip(target,left,right))
                counts['impossible_'+label]+=(gap[ok]>.001).sum((0,1))
    assert blocks
    out=dict(round=r,parent=source,episodes=episodes,blocks=blocks,windows=windows,arm_decisions=attempts,
             valid=valid,largest_step_deg=largest.round(3).tolist(),**{k:v.tolist() for k,v in counts.items()})
    print(out)
    if len(blocks)==5:
        assert windows==12000 and attempts==16000
        write(Path(__file__).resolve().parent/f'arm-commands-{r:04d}.json',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('round',type=int)
    stats(p.parse_args().round)
