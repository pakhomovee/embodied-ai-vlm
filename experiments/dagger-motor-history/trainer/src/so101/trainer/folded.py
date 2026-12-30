"""Separate home pose from the per-episode motor calibration without changing the calibration."""
import numpy as np

START_FIRST = 100_800_000
def vary_home(env, seed, a, b):
    if seed < START_FIRST or env.domain.get('profile') != 'sim2real_only':
        return
    rng=np.random.default_rng([seed,942,3])
    record={}
    env.domain['extra_home']=record
    if np.array_equal(a,np.ones_like(a)) or rng.random()>=1./3.:
        return
    # Occasional outward bimanual parked starts, so the arms move apart.
    parked=len(env.arms)==2 and rng.random()<.125
    for _ in range(3):
        if _propose(env, a, b, rng, record, parked):
            break

def _propose(env, a, b, rng, record, parked):
    original={}
    for i,side in enumerate(env.arms):
        cfg=env.station.arm
        key=side+'_home_deg'
        opening=side+'_open_pct'
        original[key]=cfg[key]
        original[opening]=cfg[opening]
        before=np.array(cfg[key],dtype=float)
        pan=rng.uniform(25,85)*(-1 if side=='left' else 1) if parked else rng.uniform(-16,16)
        shoulder=rng.uniform(0,30) if parked else rng.uniform(-12,26)
        # Partially counter-rotate the two distal joints to retain a folded reach.
        delta=np.array([pan,shoulder,rng.uniform(-7,7)-.25*shoulder,
                        rng.uniform(-8,8)-.30*shoulder,rng.uniform(-18,18)])
        low=np.array([-105.,-100.,55.,44.,-70.])
        high=np.array([105.,-52.,96.,92.,70.])
        shifted=np.clip(before+a[i]*delta,np.maximum(low,a[i]*low+b[i]),np.minimum(high,a[i]*high+b[i]))
        opened=float(rng.uniform(-2.,9.))
        cfg[key]=shifted.tolist()
        cfg[opening]+=opened
        record[side]=dict(delta_deg=(shifted-before).tolist(),open_delta_pct=opened,parked=parked)
    if _clear(env):
        return True
    cfg.update(original)
    record.clear()
    return False

def _clear(env):
    """Check the parked geometry in stock CPU physics before accepting a draw."""
    from so101.simulator.station import TabletopScene
    from so101.actuator.joints import JointDrive
    w=TabletopScene(env.station,env.config.arm_settle_steps,physics_only=True)
    for side in env.arms:
        arm=getattr(w,side)
        drive=JointDrive(arm,env.station.arm,side=side)
        home=env.station.arm[side+'_home_deg']
        if np.abs(drive.read()[:5]-home).max()>3.:
            return False
        point=next(l for l in arm.links if l.name=='gripper_frame_link').entity_pose.p
        if point[2]<.025:
            return False
        for c in w.scene.get_contacts():
            active=sum(x in arm.links for x in c.bodies)
            if active==0:continue
            # The mounted shoulder can rest on the tabletop in the nominal scene.
            if {x.name for x in c.bodies}=={'shoulder_link','Tabletop'}:continue
            # The unmodified folded arm can already rest against itself.
            if active==1 or max((np.linalg.norm(x.impulse) for x in c.points),default=0.)>.4:
                return False
    return True
