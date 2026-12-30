"""A free-space arm, driven only by issued follower targets in degrees.

This process imports the original training drive, never a validation environment.
A frozen training profile chooses its drive coefficients. No live task state,
rewards, object information, cameras or learned motor weights enter it.
"""
import os,sys
import numpy as np
import sapien
from multiprocessing.connection import Connection
from so101.actuator.joints import JointDrive
from so101.simulator.station import _add_follower
from so101.simulator.setup import station_from
from so101.evaluation.rollouts import composed_config
from functools import lru_cache

@lru_cache
def config(profile):
    if profile not in ('lift','stack','sort'):raise ValueError('Unknown training profile')
    cfg=composed_config(profile,['setup=ta_console'])
    station=station_from(cfg.setup)
    rate,rem=divmod(station.scene.physics_hz,cfg.control_hz)
    assert not rem and cfg.control_hz==30 and rate==8
    return station,rate

class FreeArms:
    def __init__(self,q,profile):
        assert q.shape==((2,6) if profile=='sort' else (1,6))
        st,self.ticks=config(profile)
        # Space arms apart to keep all inter-arm and table contacts out.
        self.scene=sapien.Scene([sapien.physx.PhysxCpuSystem()])
        self.scene.set_timestep(1/st.scene.physics_hz)
        self.drives=[]
        for i,side in enumerate(('left','right')[-len(q):]):
            arm=_add_follower(self.scene,st.layout,i*3.,q[i,:5],float(q[i,5]),st.arm,physics_only=True,side=side)
            self.drives.append(JointDrive(arm,st.arm,side=side))
        np.testing.assert_allclose(self.pose(),q[:,:5],atol=3e-5)
    def pose(self):return np.stack([d.read()[:5] for d in self.drives])
    def next(self,u):
        for d,x in zip(self.drives,u,strict=True):d.apply(x)
        for _ in range(self.ticks):self.scene.step()
        return self.pose()

def serve(fd,profile):
    channel=Connection(fd)
    try:
        while True:
            buf=channel.recv_bytes()
            kind=buf[:1]
            if kind==b'X':return
            x=np.frombuffer(buf[1:],dtype=np.float32).reshape(-1,6)
            if kind==b'I':
                sim=FreeArms(x,profile)
                out=sim.pose()
            else:
                assert kind==b'A'
                out=sim.next(x)
            channel.send_bytes(out.astype(np.float32).tobytes())
    except EOFError:pass
    finally:channel.close()
if __name__=='__main__':serve(int(sys.argv[1]),sys.argv[2])
