"""Read-only Lift replay in the original simulator from the exact student drive targets."""
import csv, multiprocessing as mp, time
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.common import block, read, digest, ckpt
from so101.trainer import parallel as p
from so101.trainer.motor import disable_builtin_queue
BASE=Path(__file__).resolve().parent

def replay(job):
    root,z=job
    seed=z['seed']
    path=root/z['file']
    assert digest(path)==z['sha256']
    with np.load(path.with_suffix('.npz')) as y:
        commands=y['commands']
    env,_,_,_=p.setup('lift',seed,physics=True,profile='sim2real_only',station_setup='ta_refined')
    disable_builtin_queue(env)
    resets=Counter()
    first=None
    def observe(m,t):
        nonlocal first
        if m['grasped'] and first is None:first=t
        resets.update(m.get('hold_interruptions',()))
    try:
        env.reset(seed=seed)
        hz=env.station.scene.physics_hz
        for cmd in commands:
            info=env.step(cmd,observe_tick=observe)[-1]
            assert np.array_equal(info['applied_action'],cmd)
        assert env.done and info['reason']==z['outcome'] and env.steps==z['steps']
        return dict(seed=seed,condition=z['condition'],outcome=z['outcome'],steps=z['steps'],
            grasp_s=first/hz if first else None,height_s=env.first_crossing_tick/hz if env.first_crossing_tick else None,
            longest_s=env.longest_hold_ticks/hz,required_s=env.required_ticks/hz,drift_mm=1000*env.max_drift,
            rotation_deg=env.config.hold_rotation_deg,**{'lost_'+k:resets[k] for k in ['grasp','height','drift','rotation']})
    finally:env.close()

if __name__=='__main__':
    parent=digest(ckpt(10))
    out=[]
    with mp.get_context('spawn').Pool(2) as pool,(BASE/'stress-hold.csv').open('w',newline='') as f:
        for bid in range(5):
            root=block(11,bid)
            for _ in range(100):
                if (root/'manifest.json').exists():break
                time.sleep(5)
            m=read(root/'manifest.json')
            assert m['parent']==parent
            jobs=[(root,z) for z in m['episodes'] if z['task']=='lift' and z['seed']==z['base'] and z['condition']=='stress']
            for row in pool.imap(replay,jobs):
                if not out:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
                w.writerow(row);f.flush();out.append(row)
            print(len(out),'grasp, height, height by 10s, median and max hold',sum(bool(r['grasp_s']) for r in out),
                  sum(bool(r['height_s']) for r in out),sum(0<(r['height_s'] or 0)<=10 for r in out),
                  np.median([r['longest_s'] for r in out]),max(r['longest_s'] for r in out),flush=True)
    assert len(out)==40
