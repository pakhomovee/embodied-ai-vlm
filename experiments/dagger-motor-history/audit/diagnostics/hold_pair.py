"""At one elevated state per episode, compare fixed-position holds with and without future stress jitter."""
import csv, json, os, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
from scripts.common import block, read, digest, ckpt
from so101.trainer import parallel as p
from so101.trainer.motor import disable_builtin_queue, draw, reconstruct
BASE=Path(__file__).resolve().parent

def branch(env,scheduled,delay,bias,error,limits,on):
    recv,send=mp.get_context('fork').Pipe(duplex=False)
    pid=os.fork()
    if pid==0:
        try:
            recv.close()
            drive=env.drives['right']
            aim=drive.read()[:5].copy()
            l,h=limits[0].T
            static=np.clip(aim-bias[0],l[:5],h[:5]).astype(np.float32)
            jaw=l[5]+0.10*(h[5]-l[5])
            for k in range(120+delay):
                if k<delay:
                    target=scheduled[env.steps,0]
                else:
                    target=np.clip(static+bias[0]+on*error[env.steps,0],l[:5],h[:5])
                info=env.step(np.r_[target,jaw])[-1]
                if env.done:break
            send.send((int(info['reason']=='success'),env.longest_hold_ticks/env.station.scene.physics_hz))
        except BaseException:send.send(traceback.format_exc())
        finally:os._exit(0)
    send.close()
    try:ret=recv.recv()
    finally:
        recv.close()
        _,status=os.waitpid(pid,0)
    if status or isinstance(ret,str):raise RuntimeError(str(ret))
    return ret

def replay(root,z):
    seed=z['seed']
    path=root/z['file']
    assert digest(path)==z['sha256']
    with np.load(path.with_suffix('.npz')) as y:
        cmd,issued,meta=y['commands'],y['issued'],json.loads(str(y['row']))['motor']
    delay,scheduled=reconstruct(meta,issued,cmd)
    d,bias,error=draw(seed,1,'stress',len(cmd)+5)
    assert d==delay
    limits=np.asarray(meta['limits'])
    env,_,_,_=p.setup('lift',seed,physics=True,profile='sim2real_only',station_setup='ta_refined')
    disable_builtin_queue(env)
    try:
        env.reset(seed=seed)
        for u in cmd:
            info=env.step(u)[-1]
            assert np.array_equal(info['applied_action'],u)
            if env.steps+delay+120>len(cmd):break
            if info['grasped'] and info['bottom_height_m']>=env.config.height_m+.015:
                assert len(os.listdir('/proc/self/task'))==1
                on=branch(env,scheduled,d,bias,error,limits,1)
                off=branch(env,scheduled,d,bias,error,limits,0)
                return dict(seed=seed,start=env.steps,delay=d,height=info['bottom_height_m'],on_success=on[0],
                            on_best_s=on[1],off_success=off[0],off_best_s=off[1])
    finally:env.close()

if __name__=='__main__':
    parent=digest(ckpt(10))
    out=[]
    with (BASE/'stress-pair.csv').open('w',newline='') as f:
        for bid in range(5):
            root=block(11,bid)
            for _ in range(100):
                if (root/'manifest.json').exists():break
                time.sleep(5)
            m=read(root/'manifest.json')
            assert m['parent']==parent
            for z in m['episodes']:
                if z['task']!='lift' or z['seed']!=z['base'] or z['condition']!='stress':continue
                row=replay(root,z)
                if row is None:continue
                if not out:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
                w.writerow(row);f.flush();out.append(row)
            print('block',bid,len(out),'success with and without noise',sum(r['on_success'] for r in out),
                  sum(r['off_success'] for r in out),flush=True)
