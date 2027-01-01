"""Independent observer of raw SAPIEN contact manifolds for full trace comparisons."""
import hashlib
import struct
import numpy as np
from scoring import FIXED,MOVING,MIN_IMPULSE

class Manifolds:
    """Hash point positions, normals, impulses, penetration and body names every tick.

    Body object IDs are scene-local. Compare by link name, with a canonical
    body order and impulse sign. No information from this class is fed back.
    """
    def __init__(self,contacts):
        self.actors=contacts
        self.sums=np.empty((10800,9),float)
        self.hashes=np.empty((10800,32),np.uint8)
        self.names={c:n.encode() for c,n in contacts.arm.items()}
        self.names[contacts.red.body]=b'red'
        self.names[contacts.table]=b'table'
        if contacts.green:self.names[contacts.green.body]=b'green'
        # The rear wall has no renderable but does have a collision shape.
        # Include each static body in the hash, with its stable native name.
        for body in contacts.scene.physx_system.rigid_static_components:
            if body not in self.names:
                label=('fixed:'+body.entity.name).encode()
                assert label not in self.names.values()
                self.names[body]=label

    def save(self,j,state):
        points=[]
        pads={FIXED.encode():[],MOVING.encode():[]}
        peak=0.;robot=table=green=0.
        for packet in self.actors.scene.get_contacts():
            x,y=packet.bodies
            left=self.names[x];right=self.names[y]
            a,b=(left,right) if left<=right else (right,left)
            for p in packet.points:
                f,n=p.impulse,p.normal
                pressure=abs(float(n@f))
                opp=right if left==b'red' else left if right==b'red' else None
                if opp in pads and pressure>MIN_IMPULSE:
                    pads[opp].append(n if left==b'red' else -n)
                if x in self.actors.arm or y in self.actors.arm:
                    peak=max(peak,pressure)
                    if x in self.actors.arm and y in self.actors.arm:robot+=pressure
                    if b'table' in (left,right):table+=pressure
                    if b'green' in (left,right):green+=pressure
                if left>right:n=-n;f=-f
                # Canonicalize only the sign of exact zero after body reversal.
                values=(*p.position,*n,*f,p.separation)
                packed=struct.pack('<10f',*(float(x) if x else 0. for x in values))
                points.append(a+b'\x00'+b+b'\x00'+packed)
        l,r=pads.values()
        lo=min((float(x@y) for x in l for y in r),default=1.)
        assert bool(lo<0)==state.grip
        self.sums[j]=[len(points),len(l),len(r),lo,peak*240.,robot*240.,table*240.,green*240.,float(state.grip)]
        self.hashes[j]=np.frombuffer(hashlib.sha256(b''.join(sorted(points))).digest(),dtype=np.uint8)
