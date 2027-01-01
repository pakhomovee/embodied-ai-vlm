"""The entire input and output contract of the geometric expert.
Positions are in mm, joint angles in physical follower degrees, angular
velocities of links/objects in rad/s. Jaw opening uses native percent.
"""
from dataclasses import dataclass
import numpy as np

def frozen(a):
    a=np.asarray(a,dtype=np.float64,order='C')
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)

@dataclass(frozen=True, slots=True)
class Contact:
    grip:bool
    fixed:float
    moving:float
    on_green:bool
    green_table:bool
    red_table:bool
    red_clear:bool
    green_clear:bool
    hand_table:bool
    table_force:float=0.
    green_force:float=0.
    support_force:float=0.
    self_force:float=0.
    fixed_down:float=0.
    moving_down:float=0.
    @property
    def tower(self):
        return self.on_green and self.green_table

@dataclass(frozen=True, slots=True)
class View:
    task:str
    q:np.ndarray
    dq:np.ndarray
    jaw:float
    jaw_speed:float
    flex:float
    red:np.ndarray
    green:np.ndarray | None
    rv:np.ndarray
    rw:np.ndarray
    gv:np.ndarray | None
    gw:np.ndarray | None
    hand:np.ndarray
    hv:np.ndarray
    hw:np.ndarray
    finger:np.ndarray
    pad:np.ndarray
    contact:Contact
    base:np.ndarray
    lower:np.ndarray
    upper:np.ndarray
    gravity:np.ndarray
    red_bottom:float
    green_top:float | None
    def __post_init__(self):
        for name in self.__slots__:
            a=getattr(self,name)
            if isinstance(a,np.ndarray):object.__setattr__(self,name,frozen(a))

@dataclass(frozen=True,slots=True)
class Decision:
    arm:np.ndarray
    close:bool
    phase:str
    stop:str=""
    def __post_init__(self):
        object.__setattr__(self,"arm",frozen(self.arm))
        object.__setattr__(self,"close",bool(self.close))
