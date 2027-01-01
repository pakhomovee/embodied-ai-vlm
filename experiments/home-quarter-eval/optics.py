"""Training-only randomization around private PILOT settings. No collision changes."""
import cv2 as cv, numpy as np, sapien, os
from functools import lru_cache
from so101.simulator.home_stream import CameraStream, WristStream
from so101.simulator.sensor import _occlusion
# The frozen wrist model operates on a fixed 160 x 120 light field. These
# coordinates are the same in every exposure, even when intrinsics change.
from so101.simulator.home_optics import SIZE as LIGHT_SIZE, response as wrist_response
_LIGHT_Y,_LIGHT_X=np.meshgrid(
 np.linspace(-1,1,LIGHT_SIZE[1],dtype=np.float32),
 np.linspace(-1,1,LIGHT_SIZE[0],dtype=np.float32),indexing='ij')
_LIGHT_RADIAL=_LIGHT_X*_LIGHT_X+.3*_LIGHT_Y*_LIGHT_Y
def wrist_direct(shaded,clear,depth,warp,calibration):
 """The PILOT lens and light model, retaining separate float32 planes."""
 def lens(x):
  return cv.remap(x,warp,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
 def shrink(x):
  return cv.resize(x,LIGHT_SIZE,interpolation=cv.INTER_AREA)
 def rgb_sum(x):
  return x[:,:,0]+x[:,:,1]+x[:,:,2]
 def blur(x,s):
  return cv.GaussianBlur(x,(0,0),s,borderType=cv.BORDER_REPLICATE)
 image=lens(clear)
 raw=shrink(image)
 light=rgb_sum(raw)
 shade=((light-rgb_sum(shrink(lens(shaded))))/(light+.022)).clip(0,1)
 z=shrink(lens(depth))
 z[z<.001]=.5
 near=((.133-z)/.060).clip(-1,1)
 meter=np.full_like(near,raw.mean()-.68-.72*(shade.mean()-.13))
 p=calibration['response']
 penumbra,diffuse,local=blur(shade,1),blur(shade,18),blur(near,13)
 light=(p['exposure']+_LIGHT_X*p['horizontal']+_LIGHT_Y*p['vertical']
       +_LIGHT_RADIAL*p['falloff']+near*p['depth']+penumbra*p['narrow']
       +local*p['local_depth']+diffuse*(p['broad']+_LIGHT_X*p['shadow_horizontal']+near*p['shadow_depth'])
       -(meter*p['auto_exposure']).clip(-.14,.14)).clip(.15,1.25)
 rgb=wrist_response(image,cv.resize(light,image.shape[1::-1]),p)
 return (cv.GaussianBlur(rgb,(7,7),calibration['sigma_px']).clip(0,1)*255).astype(np.uint8)

W,H=192,144
MODE='pilot-decision-192-v1'
# Both views stay uncropped. Half-pixel correction preserves center coordinates
# under the native intrinsics() convention, including the phone's unequal scales.
def reduced_K(k,w,h):
 a=np.asarray(k,dtype=float).copy()
 for j,scale in enumerate((W/w,H/h)):
  a[j,j]*=scale
  a[j,2]=(a[j,2]+.5)*scale-.5
 return a
GRID=np.indices((H,W),np.float32)[::-1].transpose(1,2,0).copy()
def distortion(k,coeff):
 return cv.undistortPoints(GRID.reshape(-1,1,2),k,np.asarray(coeff),P=k).reshape(H,W,2)
Y,X=np.ogrid[-.5:.5:144j,-.5:.5:192j]
SHADE=(.982-.11*X-.08*Y*Y+.11*np.exp(-((X+.21)**2+Y*Y)*12)).astype(np.float32)
@lru_cache(2)
def registered(calibration):
 import json
 return phone_pose(json.loads(calibration))

from so101.simulator.home_copy import HomeCopy,phone_pose,optical_pose,intrinsics,OPTICAL,surfaces
from ported import camera_effects,corrupt

cv.setNumThreads(1)
VIEWS=('phone','wrist')
def settings(case):
 if not case.visual:return {}
 r=case.rng(91)
 cfg={}
 for name,T,R in [('phone',15,5),('wrist',5,10)]:
  cfg[name]=dict(translation=r.uniform(-T,T,3),rotvec=r.uniform(-R,R,3),zoom=r.uniform(.95,1.05),extra=r.uniform(-2.5,2.5,3) if name=='wrist' and r.random()<1/3 else np.zeros(3))
 cfg['effects']=camera_effects(case.seed,2)
 cfg.update(kelvin=r.uniform(2800,8000),ambient=r.uniform(.55,1.45),key=r.uniform(.45,1.55),tilt=r.uniform(0,45),axis=r.standard_normal(3),fill=r.uniform(0,.5),shadow=r.uniform(1,14),table=r.uniform(.65,1.30),channels=r.uniform(.88,1.12,3),robot=r.uniform(.85,1.15,3),table_rough=r.uniform(.45,1),robot_rough=r.uniform(.5,1),table_spec=r.uniform(0,.35),robot_spec=r.uniform(0,.30))
 cfg['blocks']=[dict(pigment=r.uniform(.65,1.30,3),finish=r.choice(['plain','fine','end']).item(),marks=int(r.integers(0,4)),rot=r.integers(0,4,3)) for _ in range(1+(case.task=='stack'))]
 return cfg
def pose_delta(p,d):
 x=np.eye(4)
 x[:3,:3]=cv.Rodrigues(np.radians(d['rotvec']))[0]
 x[:3,3]=d['translation']+d['extra']
 return p@x
def surface(entity,tint,rough,spec):
 count=0
 for component in entity.components:
  if not isinstance(component,sapien.render.RenderBodyComponent):continue
  for shape in component.render_shapes:
   for part in getattr(shape,'parts',[shape]):
    mat=part.material
    if mat is None:continue
    mat.base_color=[*tint,1.]; mat.roughness=rough;mat.specular=spec
    assert np.allclose(mat.base_color[:3],tint) and np.isclose(mat.roughness,rough) and np.isclose(mat.specular,spec)
    count+=1
 return count
def pigment(entity,desc,rng):
 old=entity.find_component_by_type(sapien.render.RenderBodyComponent)
 mesh=surfaces.block_mesh(entity.name.removeprefix('display-').split('_')[0],0.0145)
 material=mesh.material
 a=cv.imread(str(surfaces.ASSETS/(entity.name.removeprefix('display-').split('_')[0]+'.png')))[:,:,::-1]
 a=cv.resize(a,(192,192),interpolation=cv.INTER_AREA).astype(np.float32)
 y,x=np.mgrid[-1:1:192j,-1:1:192j]
 angle=rng.uniform(0,np.pi)
 if desc['finish']=='fine':
  a*=1+.05*np.sin((x*np.sin(angle)+y*np.cos(angle))*65+3*np.sin(y*5))[:,:,None]
 elif desc['finish']=='end':
  a*=1+.07*np.cos(np.hypot(x-.35,y+.12)*44)[:,:,None]
 else:a[:]=a.mean(axis=(0,1))
 for _ in range(desc['marks']):
  cv.circle(a,tuple(rng.integers(16,175,2).tolist()),int(rng.integers(3,11)),tuple((a.mean(axis=(0,1))*.55).tolist()),-1)
 img=np.empty((192,192,4),np.uint8)
 img[:,:,:3]=a.clip(0,255);img[:,:,3]=255
 material.base_color_texture=sapien.render.RenderTexture2D(img,'R8G8B8A8Unorm',address_mode='mirror',srgb=True)
 material.base_color=[*desc['pigment'],1.]
 # A cube symmetry rotates only the visual mesh, preserving the rounded solid.
 rotation=np.eye(4)
 for axis,turn in zip(np.eye(3),desc['rot']):
  rotation[:3,:3]=rotation[:3,:3]@cv.Rodrigues(axis*float(turn)*np.pi/2)[0]
 mesh.local_pose=sapien.Pose(rotation)
 body=sapien.render.RenderBodyComponent();body.attach(mesh);entity.remove_component(old);entity.add_component(body)
 assert np.allclose(material.base_color[:3],desc['pigment'])
def direction(v,o):
 v=np.array(v)/np.linalg.norm(v)
 a=np.cross(v,o['axis']);a/=np.linalg.norm(a)
 return cv.Rodrigues(a*np.radians(o['tilt']))[0]@v
class Exposure:
 """The native stream calls copy only when the actor reads the frame."""
 __slots__=('owner','tick','view')
 def __init__(self,sim,view):
  import weakref
  self.owner=weakref.ref(sim)
  self.tick=sim.tick
  self.view=view
 def copy(self):
  sim=self.owner()
  assert sim.tick==self.tick+16 and sim.exposed==self.tick
  return sim.pixels(self.view,self.tick)
class Capture(HomeCopy):
 def __init__(self,case,*args,**kw):
  self.case_id=case
  self.params=settings(case)
  self.targets={}
  assert kw.pop('timed_phone') and kw.pop('timed_wrist')
  super().__init__(*args,**kw,timed_phone=False,timed_wrist=False)
  # Resolve the exposure ticks that the native 30 Hz queues would deliver at
  # sample times 120+40k. All skipped frames would be superseded unread.
  self._phone_stream=CameraStream(self.hz,self.cfg['phone_lag_s'],'phone')
  self._wrist_stream=WristStream(self.hz,self.cfg['wrist_lag_s'])
  for stream in (self._phone_stream,self._wrist_stream):
   assert stream.period==8 and stream.delay==13
   stream.next_capture=((120-stream.delay)//stream.period)*stream.period
   stream.period*=5
  self.captured=0
  self.graphics=None
  if os.getenv('PILOT_GROUP')=='1':
   from grouped import DeviceFrames
   self.graphics=DeviceFrames(self)
  from acceleration import install
  install(self)
 def _cameras(self,data):
  # The frozen code registers the phone before intrinsics or extrinsics change.
  import json
  cfg=self.cfg; o=self.params
  nominal=registered(json.dumps({k:data[k] for k in ('marks_xy_mm','marks_uv','phone_K')},sort_keys=True))
  scene=self.scene
  scene.set_ambient_light(cfg['ambient'])
  self.key=scene.add_directional_light(cfg['direction'],cfg['key'],shadow=True,
    position=[.24,0,.1],shadow_scale=.55,shadow_near=-1,shadow_far=1,shadow_map_size=2048)
  scene.add_directional_light([-.6,-.5,-1],[.28]*3)
  self._unshadowed=scene.add_directional_light(cfg['direction'],[0.]*3,shadow=False)
  phone=scene.add_camera('phone',W,H,1.,.01,4.)
  phone.entity.pose=optical_pose(nominal)
  # Only renderable components move to the graphics copies. There are
  # no colliders, drives or dynamic bodies on these display entities.
  self.proxies={}
  for src in [*(l.entity for l in self.arm.links),*self.cubes]:
   dst=sapien.Entity();dst.name='display-'+src.name
   dst.pose=src.pose
   for body in list(src.components):
    if isinstance(body,sapien.render.RenderBodyComponent):
     src.remove_component(body);dst.add_component(body)
   scene.add_entity(dst);self.proxies[src]=dst
  self.display_cubes=[self.proxies[e] for e in self.cubes]
  holder=next(self.proxies[l.entity] for l in self.arm.links if l.name=='gripper_link')
  wrist=scene.add_mounted_camera('wrist',holder,optical_pose(self.wrist_mount),W,H,1.,.018,4.)
  self.views={'phone':phone,'wrist':wrist}
  for name,w,h,near in (('phone',1280,720,.01),('wrist',640,480,.018)):
   k=reduced_K(cfg[name+'_K'],w,h)
   cfg[name+'_K']=k.tolist();intrinsics(self.views[name],k,near)
  self.warp=distortion(np.asarray(cfg['wrist_K']),cfg['wrist_D'])
  cfg['wrist_light']['sigma_px']*=W/640
  self.params['render_profile']=MODE
  if not self.case_id.visual:return
  for name,b in [('phone',nominal),('wrist',self.wrist_mount)]:
   p=pose_delta(b,o[name])
   k=np.array(cfg[name+'_K'],float)
   k[0,0]*=o[name]['zoom'];k[1,1]*=o[name]['zoom']
   cfg[name+'_K']=k.tolist()
   cam=self.views[name]
   if name=='phone':cam.entity.pose=optical_pose(p)
   else:
    self.wrist_mount=p
    cam.local_pose=optical_pose(p)
    self.warp=distortion(k,cfg['wrist_D'])
   intrinsics(cam,k,.01 if name=='phone' else .018)
   actual=cam.entity.pose if name=='phone' else cam.local_pose
   assert np.allclose([cam.fx,cam.fy],[k[0,0],k[1,1]])
   np.testing.assert_allclose(actual.to_transformation_matrix(),optical_pose(p).to_transformation_matrix(),atol=1.e-5)
  tint=np.array([np.interp(o['kelvin'],(2800,6500,8000),v) for v in [(1.,1.,.87),(.68,1.,.91),(.42,1.,1.)]])
  self.scene.set_ambient_light(tint*np.array(cfg['ambient'])*o['ambient'])
  self.key.color=tint*np.array(cfg['key'])*o['key']
  self.key.shadow_half_size=o['shadow']
  cfg['direction']=direction(cfg['direction'],o).tolist()
  cfg['wrist_light']['direction']=direction(cfg['wrist_light']['direction'],o).tolist()
  self.key.entity_pose=sapien.Pose(self.key.entity_pose.p,sapien.math.shortest_rotation([1,0,0],np.array(cfg['direction'])))
  assert np.isclose(self.key.shadow_half_size,o['shadow'])
  lights=[c for ent in self.scene.entities for c in ent.components if isinstance(c,sapien.render.RenderDirectionalLightComponent)]
  fill=next(x for x in lights if x!=self.key and x!=self._unshadowed)
  fill.color=tint*o['fill']
  table=next(e for e in self.scene.entities if e.name=='laminate')
  o['table_parts']=surface(table,o['channels']*o['table'],o['table_rough'],o['table_spec'])
  o['robot_parts']=sum(surface(self.proxies[l.entity],o['robot'],o['robot_rough'],o['robot_spec']) for l in self.arm.links)
  assert o['table_parts']>0 and o['robot_parts']>0
  r=self.case_id.rng(92)
  for entity,desc in zip(self.cubes,o['blocks'],strict=True):pigment(self.proxies[entity],desc,r)
 def render(self,view='phone',samples=1):
  assert view in VIEWS and self.tick>=104 and (self.tick-104)%40==0 and samples==1
  if self.tick>104+269*40:return None
  if view=='phone':
   self.exposed=self.tick
   for source,target in self.proxies.items():target.pose=source.pose
  return Exposure(self,view)
 def pixels(self,view,tick):
  self.captured+=1
  cam=self.views[view]
  if self.graphics:
   rgb,depth,seg,clear=self.graphics.images(self,view)
  elif view=='phone':
   self.scene.update_render();cam.take_picture()
   rgb=cam.get_picture('Color')[:,:,:3].clip(0,1)
   depth=-cam.get_picture('Position')[:,:,2]
  if view=='phone':
   rgb*=(1-.026*_occlusion(depth))[:,:,None]
   rgb*=SHADE[:,:,None]
   pixels=(cv.GaussianBlur(rgb,(3,3),.72*H/720).clip(0,1)*255).astype(np.uint8)
  else:
   pixels=(wrist_direct(rgb,clear,depth,self.warp,self.cfg['wrist_light']) if self.graphics
           else super().render(view,1))
  if not self.graphics:seg=cam.get_picture('Segmentation')[:,:,1]
  if view=='wrist':
   seg=cv.remap(seg.astype(np.float32),self.warp,None,cv.INTER_NEAREST,borderMode=cv.BORDER_REPLICATE)
  pose=cam.global_pose.to_transformation_matrix().astype(float)
  p=np.array([b.pose.p for b in self.display_cubes],float)
  xyz=(p-pose[:3,3])@pose[:3,:3]@OPTICAL
  px=cv.projectPoints(xyz,np.zeros(3),np.zeros(3),np.array(self.cfg[view+'_K'],float),np.array(self.cfg['wrist_D']) if view=='wrist' else None)[0].reshape(-1,2)
  # Two linear pixel-center transformations cancel in unit coordinates.
  wh=np.array([cam.width,cam.height])
  target=np.zeros((2,2),np.float32);valid=np.zeros(2,bool);area=np.zeros(2,np.int32)
  for j,b in enumerate(self.display_cubes):
   uv=(px[j]+.5)/wh
   area[j]=np.count_nonzero(seg==(self.graphics.seg[view][j] if self.graphics else b.per_scene_id))
   if xyz[j,2]>cam.near and np.isfinite(uv).all() and (uv>=0).all() and (uv<1).all():
    target[j]=uv
    valid[j]=area[j]>=1
  self.targets[view,tick]=(target,valid,area,p,pose)
  return pixels

def observe(w):
 s=w.sim; x=s.observe(hide_model=False)
 t=s.tick
 assert t==120+8*w.i and w.i%5==0
 rgb=[]; labels=[]
 for name in VIEWS:
  exposure=int(round(x[name+'_t']*240))
  assert exposure==t-16 and s.targets.get((name,exposure)) is not None
  labels.append(s.targets.pop((name,exposure)))
  frame=x[name]
  assert frame.shape==(H,W,3) and frame.dtype==np.uint8
  rgb.append(frame)
 frames=corrupt(np.stack(rgb),s.params.get('effects'),w.case.seed,exposure)
 xy,visible,area,poses,cameras=[np.stack(k) for k in zip(*labels)]
 assert np.array_equal(poses[0],poses[1])
 return dict(rgb=frames,xy=xy,visible=visible,area=area,exposure_positions=poses[0],cameras=cameras,times=np.array([exposure,exposure+13,t,t],np.int32))
