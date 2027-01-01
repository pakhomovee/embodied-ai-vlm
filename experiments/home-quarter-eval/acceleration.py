"""A local binary64 implementation of the pinned six-channel servo update."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from runstate import ROOT,D,read,digest
@lru_cache(1)
def native():
    path=ROOT/'throughput/servo.so'
    info=read(path.with_suffix('.json'))
    assert digest(path)==info['binary'] and digest(D/'servo_kernel.cpp')==info['source']
    fn=ct.CDLL(str(path)).advance
    fn.argtypes=[ct.c_void_p]*2+[ct.c_int]+[ct.c_void_p]*6
    fn.restype=None
    return fn
def install(sim):
    if os.environ.get('PILOT_REFERENCE_SERVO')=='1':return
    servo=sim.servo
    assert servo.bounded_slip
    fixed=np.ascontiguousarray(np.stack([servo.whole,servo.fraction,
         *(servo.p[x] for x in ('command_gain','sliding_rate','compliance','neighbor',
         'breakaway','load_friction','sliding_fraction','bias','sliding_load','momentum','rotor_gain')),
         servo.scale,servo.zero,servo.k,servo.lower,servo.upper]),dtype='f8')
    out=np.empty(6,'f8')
    assert fixed.shape==(18,6)
    fn=native()
    arrays=[fixed,servo.history,servo.command,servo.position,servo.speed,out]
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in arrays)
    args=[a.ctypes.data for a in arrays]
    args.insert(2,len(servo.history))
    passive=servo.arm.compute_passive_force
    assert passive(True,False).dtype==np.float32
    # Owned by the same episode as the servo. No raw pointers survive reset.
    class Step:
        def __init__(self):
            self.arrays=arrays
            self.request=servo.request
            self.address=self.request.ctypes.data
        def __call__(self):
            g=passive(True,False)
            fn(*args,self.address,g.ctypes.data)
            return out
    apply=Step()
    def send(angles):
        apply.request[:]=(angles-servo.zero)/servo.scale
    servo.send=send
    servo.advance=apply
if __name__=='__main__':
    import subprocess
    from runstate import atomic
    p=ROOT/'throughput/servo.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-ffp-contract=off','-fno-fast-math',str(D/'servo_kernel.cpp'),'-o',str(p)],check=True)
    atomic(p.with_suffix('.json'),dict(source=digest(D/'servo_kernel.cpp'),binary=digest(p)))
