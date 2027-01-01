"""Read-only Cartesian and joint telemetry for expert and student development.

An interval ends at a physics tick. The winning hold/dwell and any earlier
unsuccessful starts are distinguished without exposing any score to a policy.
"""
import numpy as np

class Recorder:
    def __init__(self,w):
        self.tip=w.links['gripper_frame_link']
        self.q=w.sim.arm
        self.positions=np.empty((10801,8),dtype=np.float32)
    def before(self,w,substep):
        record=self.positions[w.score.ticks]
        record[:3]=self.tip.entity_pose.p
        record[3:]=self.q.get_qpos()[:5]
    def finish(self,w,meta):
        self.before(w,0)
        p=self.positions[:w.score.ticks+1]
        out=measure(p,np.asarray(w.ticks),np.asarray(w.detail),meta)
        return p,out

def stats(a):
    if len(a)==0:return None
    avg,median,p95,peak=np.mean(a),*np.percentile(a,[50,95,100])
    return dict(mean=float(avg),median=float(median),p95=float(p95),peak=float(peak))

def measure(p,ticks,detail,meta):
    n=meta['ticks']
    assert len(p)==n+1 and len(ticks)==n==len(detail)
    assert np.isfinite(p).all() and n<=10800
    if n==0:return {}
    step=np.diff(p.astype(np.float64),axis=0)
    speed=np.linalg.norm(step[:,:3],axis=1)*240000.
    downward=np.maximum(0.,-step[:,2]*240000.)
    joint=np.rad2deg(step[:,3:])*240.
    angular=np.linalg.norm(joint,axis=1)
    stack=meta['case']['task']=='stack'
    table=ticks[:,8].astype(bool)
    contact=ticks[:,0].astype(bool)
    # Natively loaded pose instead of predicted jaw intent.
    first=meta.get('grasp') or n
    scored_start=n-(120 if stack else 720) if meta['ok'] else n
    prologue=slice(0,first)
    # Report moving intervals above a joint OR Cartesian noise floor
    # separately so a long unsuccessful wait cannot imply a slower expert.
    active=((speed>5.)|(angular>3.))&(np.arange(n)<scored_start)
    return dict(ticks=n,moving_ticks=int(active.sum()),
        table_ticks=int(table.sum()),hand_table=bool(table.any()),
        table_entry_mm_s=float(np.max(downward[table],initial=0.)),
        grasp_s=meta.get('grasp')/240 if meta.get('grasp') else None,
        lifted_s=meta.get('lift')/240 if meta.get('lift') else None,
        placed_s=meta.get('placement')/240 if meta.get('placement') else None,
        path_mm=float(speed.sum()/240.),moving_tcp_mm_s=stats(speed[active]),
        moving_joint_deg_s=stats(angular[active]),approach_tcp_mm_s=stats(speed[prologue]),
        approach_joint_deg_s=stats(angular[prologue]),peak_joint_deg_s=np.abs(joint).max(axis=0).tolist(),
        max_tcp_mm_s=float(speed.max()),max_angular_deg_s=float(angular.max()),
        peak_contact_N=float(np.max(ticks[:,1:3])*240),opposed_ticks=int(contact.sum()),
        speed_at_grasp_mm_s=float(speed[first-1]) if meta.get('grasp') else None,
        downward_at_grasp_mm_s=float(downward[first-1]) if meta.get('grasp') else None,
        ejected=bool(np.any(detail[:,0]<-.04)))
