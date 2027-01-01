"""One GPU group per simulator, three fixed light passes per requested exposure.
Replicas hold graphics only and share one set of exposure-time transforms.
"""
import numpy as np
import cv2 as cv
import sapien
class DeviceFrames:
    def __init__(self,s):
        import torch
        torch.set_num_threads(1)
        self.torch=torch
        self.entries=list(s.scene.render_system.render_bodies)
        for i,b in enumerate(self.entries):
            for shape in b.render_shapes:shape.set_gpu_pose_batch_index(i)
        phone=s.views['phone'];wrist=s.views['wrist']
        phone.set_gpu_pose_batch_index(len(self.entries))
        wrist.set_gpu_pose_batch_index(len(self.entries)+1)
        rigs=[phone];self.aux=[]
        self.seg={'phone':[e.per_scene_id for e in s.display_cubes]}
        lights=s.scene.render_system.lights
        fill=next(c for c in lights if c!=s.key and c!=s._unshadowed)
        direction=np.asarray(s.cfg['wrist_light']['direction'])
        for shade in (True,False):
            scene=sapien.Scene([sapien.render.RenderSystem()])
            scene.set_ambient_light(s.scene.render_system.ambient_light)
            copies={}
            for i,body in enumerate(self.entries):
                clone=body.clone()
                for shape in clone.render_shapes:shape.set_gpu_pose_batch_index(i)
                entity=sapien.Entity();entity.pose=body.entity_pose;entity.add_component(clone)
                scene.add_entity(entity)
                copies[body.entity]=entity
            if shade:self.seg['wrist']=[copies[e].per_scene_id for e in s.display_cubes]
            sun=scene.add_directional_light(direction,s.key.color if shade else [0.,0.,0.],shadow=shade,
                position=s.key.entity_pose.p,shadow_scale=.55,
                shadow_near=s.key.shadow_near,shadow_far=s.key.shadow_far,shadow_map_size=s.key.shadow_map_size)
            sun.shadow_half_size=s.key.shadow_half_size
            scene.add_directional_light([-.6,-.5,-1],fill.color)
            scene.add_directional_light(direction,[0.,0.,0.] if shade else s.key.color,shadow=False)
            mount=copies.get(wrist.entity)
            if mount is None:
                mount=sapien.Entity();mount.pose=wrist.entity_pose;scene.add_entity(mount)
            cam=scene.add_mounted_camera('wrist',mount,wrist.local_pose,192,144,1.,.018,4.)
            cam.set_perspective_parameters(wrist.near,wrist.far,wrist.fx,wrist.fy,wrist.cx,wrist.cy,wrist.skew)
            cam.set_gpu_pose_batch_index(len(self.entries)+1)
            self.aux.append(scene)
            rigs.append(cam)
            scene.update_render()
        s.scene.update_render()
        self.entries.extend([phone,wrist])
        self.rigs=rigs
        self.system=sapien.render.RenderSystemGroup([s.scene.render_system]+[x.render_system for x in self.aux])
        self.stream=torch.cuda.Stream()
        self.system.set_cuda_stream(self.stream.cuda_stream)
        self.names=['Color','Position','Segmentation']
        self.group=self.system.create_camera_group(self.rigs,self.names)
        self.cpu=torch.empty((len(self.entries),7),dtype=torch.float32,pin_memory=True)
        self.poses=self.cpu.numpy()
        self.gpu=torch.empty_like(self.cpu,device='cuda')
        self.system.set_cuda_poses(sapien.pysapien.CudaArray(self.gpu))
        self.host={}
    def capture(self):
        for row,body in zip(self.poses,self.entries,strict=True):
            p=body.entity_pose;row[:3],row[3:]=p.p,p.q
        with self.torch.cuda.stream(self.stream):
            self.gpu.copy_(self.cpu,non_blocking=True)
            self.system.update_render()
            self.stream.synchronize()
            self.group.take_picture()
            for name in self.names:
                t=self.group.get_picture_cuda(name).torch()
                if name!='Color':t=t[:2]
                if name not in self.host:
                    self.host[name]=self.torch.empty_like(t,device='cpu',pin_memory=True)
                self.host[name].copy_(t,non_blocking=True)
            self.stream.synchronize()
        # One contiguous conversion for the three RGBA buffers. This avoids
        # three strided clip operations and extra CUDA kernels per exposure.
        src=self.host['Color'].numpy()
        assert src.shape==(3,144,192,4) and src.dtype==np.float32
        rgb=cv.cvtColor(src.reshape(-1,192,4),cv.COLOR_RGBA2RGB)
        rgb.clip(0.,1.,out=rgb)
        self.colors=rgb.reshape(3,144,192,3)
    def images(self,s,view):
        if view=='phone':self.capture()
        i=int(view=='wrist')
        rgb=self.colors[i]
        depth=-self.host['Position'].numpy()[i,:,:,2]
        seg=self.host['Segmentation'].numpy()[i,:,:,1]
        clear=self.colors[2] if i else None
        return rgb,depth,seg,clear
