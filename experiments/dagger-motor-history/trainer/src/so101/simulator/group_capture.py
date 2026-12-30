"""SAPIEN camera groups driven from the current CPU PhysX transforms."""
import os

import sapien


class CameraBatch:
    def __init__(self, scene, cameras, labels):
        import torch

        self.cameras = tuple(cameras.values())
        self.packed = os.getenv("SO101_PACK_CAPTURE") == "1"
        self.entries = [*scene.render_system.render_bodies, *self.cameras]
        for i, body in enumerate(self.entries):
            for shape in getattr(body, "render_shapes", [body]):
                shape.set_gpu_pose_batch_index(i)
        self.system = sapien.render.RenderSystemGroup([scene.render_system])
        self.stream = torch.cuda.Stream()
        self.system.set_cuda_stream(self.stream.cuda_stream)
        names = ["Color", "Position"] + (["Segmentation"] if labels else [])
        self.group = self.system.create_camera_group(list(self.cameras), names)
        self.cpu = torch.empty((len(self.entries), 7), dtype=torch.float32, pin_memory=True)
        self.poses = self.cpu.numpy()
        self.gpu = torch.empty_like(self.cpu, device="cuda")
        self.system.set_cuda_poses(sapien.pysapien.CudaArray(self.gpu))
        self.names = names
        self.host = {}

    def capture(self):
        import torch

        # A camera group bypasses the CPU renderer's automatic transform upload.
        # Include the parent entity of each wrist camera and all moving links.
        for row, body in zip(self.poses, self.entries, strict=True):
            pose = body.entity_pose
            row[:3], row[3:] = pose.p, pose.q
        with torch.cuda.stream(self.stream):
            return self._read()

    def _read(self):
        import torch

        self.gpu.copy_(self.cpu, non_blocking=True)
        self.system.update_render()
        # Finish the pose upload before submitting the Vulkan camera group.
        self.stream.synchronize()
        self.group.take_picture()
        for name in self.names:
            src = self.group.get_picture_cuda(name).torch()
            if self.packed:
                # Copy the same bytes consumed by the CPU renderer. Keep
                # segmentation IDs and optical depth in their native types.
                if name == "Color":
                    src = src.clamp(0, 1).mul_(255).to(torch.uint8)
                elif name == "Position":
                    src = src[..., 2].contiguous()
                else:
                    src = src[..., 1].contiguous()
            if name not in self.host:
                self.host[name] = torch.empty_like(src, device="cpu", pin_memory=True)
            self.host[name].copy_(src, non_blocking=True)
        self.stream.synchronize()
        return self.host["Color"].numpy(), self.host["Position"].numpy()
