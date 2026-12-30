"""One versioned simulator score per frozen canonical actor."""
from pathlib import Path
import os
ID='follower-calibrated-v1'
BASE=Path(os.environ['RUN_DATA'])/ID
CASES={'lift':[0,13,16,28,35], 'stack':[22,37,75], 'sort':[4,36,93]}
LIMIT={'lift':300,'stack':390,'sort':1350}
CONFIG=dict(protocol=ID,actor_index=0,simulation='physical',visual='ta-rgb-v1',
            sim_commit='256cc90f64cde6bc86ef34b2b0f1ac2162949dc4',
            station='station_8490',wrist_fit=True,control_hz=30,stride=5,episode_seed=9000000,
            joint_frame='follower',extra_offsets=False,jaw='CalibratedGripper',
            correction=False,arm_rate_limit=None,absolute_limits=True)
def validate(row,r,sha):
    assert all(row.get(k,'missing')==v for k,v in CONFIG.items()), (r,row.get('protocol'))
    assert row['round']==r and row['sha256']==sha
    if 'case' in row:
        task=row['task']
        assert row['case'] in CASES[task] and row['limit']==LIMIT[task]
        assert row['wrapper_offsets']==[[0.]*6]*(2 if task=='sort' else 1)
        assert row['success']==int(row['reason']=='success') and row['reason']!='wrapper_rejected'
    else:
        assert row['cases']==CASES and row['limits']==LIMIT and row['episodes']==11
        for task,ids in CASES.items():
            g=row['by_task'][task]
            assert 0<=g['success']<=g['episodes']==len(ids)
        assert row['total']==sum(row['by_task'][t]['success'] for t in CASES)
        if r==0:assert row['parity_values']>0 and row['source_round']==82

def verify_trace(row,z):
    """Verify the actual jaw commands in follower units, including the initial command."""
    import numpy as np
    n=row['steps']
    arms=2 if row['task']=='sort' else 1
    a,q=np.asarray(z['action']),np.asarray(z['q'])
    assert 0<n<=row['limit'] and a.shape==q.shape==(n,6*arms)
    assert np.isfinite(a).all() and np.isfinite(q).all()
    assert z['bits'].shape==(n,arms)
    jaw=a[:,5::6]
    previous=np.vstack([q[0,5::6],jaw[:-1]])
    lo,hi=np.asarray(row['jaw_limits']).T
    delta=.1*(hi-lo)
    expected=np.where(z['bits'],np.maximum(lo+delta,previous-delta),
                      np.minimum(lo+.48*(hi-lo),previous+delta))
    np.testing.assert_allclose(jaw,expected,rtol=0,atol=1e-5)
    if not row['round']:
        assert row['parity_values']==((n+4)//5)*30*arms*6
