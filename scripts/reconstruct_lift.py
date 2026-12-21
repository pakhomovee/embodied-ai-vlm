"""Path trace a frozen SAPIEN Lift scene under the configured area lights."""
import argparse
import json
import time
from pathlib import Path

import cv2
import drjit as dr
import mitsuba as mi
import numpy as np
from omegaconf import OmegaConf

from so101.config import compose_run
from so101.simulator.lift import LiftScene
from so101.simulator.ray_backend import configure_renderer


def world_meshes(lift, cfg):
    return scene_meshes(lift.scene, cfg, {lift.cube.name})


def scene_meshes(scene, cfg, blocks, include=None, *, use_material_roughness=False):
    meshes = {}
    for body in scene.render_system.render_bodies:
        if include is not None and body.entity.name not in include:
            continue
        name = body.entity.name
        surface = {"Tabletop": "tabletop", "Boundary tape": "tape",
                   "Portrait stage": "tabletop", "Catalogue floor": "tabletop"}.get(name, "block" if name in blocks else "hardware")
        for shape in body.render_shapes:
            transform = (body.entity.pose * shape.local_pose).to_transformation_matrix()
            if hasattr(shape, "half_size"):
                scale = shape.half_size
            elif hasattr(shape, "radius") and hasattr(shape, "half_length"):
                scale = [shape.half_length, shape.radius, shape.radius]
            elif hasattr(shape, "radius"):
                scale = [shape.radius] * 3
            else:
                scale = shape.scale
            for part in shape.parts:
                material = part.material
                paint = {"type": "rgb", "value": list(material.base_color[:3])}
                if material.base_color_texture is not None:
                    pixels = material.base_color_texture.download()[..., :3].copy()
                    paint = {"type": "bitmap", "bitmap": mi.Bitmap(pixels), "raw": not material.base_color_texture.is_srgb}
                bsdf = mi.load_dict({"type": "principled", "base_color": paint,
                                     "metallic": material.metallic if use_material_roughness else 0.0,
                                     "roughness": material.roughness if use_material_roughness else cfg.roughness[surface]})
                props = mi.Properties()
                props["bsdf"] = bsdf
                xyz = np.einsum("ni,ji->nj", part.vertices * scale, transform[:3, :3]) + transform[:3, 3]
                normals = np.einsum("ni,ji->nj", part.get_vertex_normal() / scale, transform[:3, :3])
                if not (np.isfinite(xyz).all() and np.isfinite(normals).all()):
                    raise ValueError(f"Nonfinite exported mesh attributes for {name}")
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                uv = part.get_vertex_uv().copy()
                textured = uv.shape == (len(xyz), 2)
                mesh = mi.Mesh(name, len(xyz), len(part.triangles), props,
                               has_vertex_normals=True, has_vertex_texcoords=textured)
                values = mi.traverse(mesh)
                values["vertex_positions"] = xyz.astype("float32").ravel()
                values["vertex_normals"] = normals.astype("float32").ravel()
                if textured:
                    values["vertex_texcoords"] = uv.ravel()
                triangles = part.triangles
                if shape.front_face == "clockwise":
                    triangles = triangles[:, ::-1]
                values["faces"] = triangles.ravel()
                values.update()
                meshes[f"shape_{len(meshes)}"] = mesh
    return meshes


def sensor(camera):
    # Square-pixel intermediate film. Convert back to native horizontal focal
    # length before applying the course distortion map.
    width = round(camera.width * camera.fy / camera.fx)
    m = camera.global_pose.to_transformation_matrix()
    pose = mi.ScalarTransform4f.look_at(origin=m[:3, 3], target=m[:3, 3] + m[:3, 0], up=m[:3, 2])
    return mi.load_dict({
        "type": "perspective", "to_world": pose, "fov_axis": "x",
        "fov": np.rad2deg(2 * np.arctan(width / (2 * camera.fy))),
        "near_clip": camera.near, "far_clip": camera.far,
        "film": {"type": "hdrfilm", "width": width, "height": camera.height,
                 "rfilter": {"type": "box"}},
    })


def rgb_frame_steps(scene, cam_sensor, camera, sample_map, cfg):
    """Yield between complete sample batches, then yield one finished RGB frame."""
    if cfg.samples < 1 or cfg.batch_samples < 1:
        raise ValueError("Sample counts must be positive")
    linear = None
    for start in range(0, cfg.samples, cfg.batch_samples):
        count = min(cfg.batch_samples, cfg.samples - start)
        batch = mi.render(scene, sensor=cam_sensor, spp=count, seed=cfg.pixel_seed + start)
        if mi.variant() in ("cuda_ad_rgb", "metal_ad_rgb"):
            # Keep partial films on device. Materialize each batch to bound graph size.
            weighted = batch * (count / cfg.samples)
            linear = weighted if linear is None else linear + weighted
            dr.eval(linear)
        else:
            batch = np.array(batch)
            if linear is None:
                linear = np.zeros_like(batch)
            linear += batch * (count / cfg.samples)
        if start + count < cfg.samples:
            yield None
    linear = np.asarray(linear)
    if sample_map is None:
        yy, xx = np.indices((camera.height, camera.width), dtype=np.float32)
    else:
        xx, yy = sample_map.transpose(2, 0, 1)
    x = (xx - camera.cx) * camera.fy / camera.fx + linear.shape[1] / 2
    y = yy - camera.cy + camera.height / 2
    linear = cv2.remap(linear, x.astype("float32"), y.astype("float32"), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    srgb = np.where(linear <= 0.0031308, linear * 12.92,
                    1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055)
    yield np.rint(255 * srgb.clip(0, 1)).astype(np.uint8)


def rgb_frame(scene, cam_sensor, camera, sample_map, cfg):
    for frame in rgb_frame_steps(scene, cam_sensor, camera, sample_map, cfg):
        if frame is not None:
            return frame


def advance_reference(lift, cfg):
    phase = cfg.reference_phase
    if phase == "reset":
        return []
    if phase not in ("approach", "contact") or cfg.seed != 3:
        raise ValueError("Scripted approach and contact reference poses require Lift seed 3")
    grasp = cfg.grasp
    stages = ("approach",) if phase == "approach" else ("approach", "descend", "close")
    for stage in stages:
        start = lift.right.qpos.copy()
        goal = np.asarray(grasp[stage])
        for step in range(grasp.ramp_steps + grasp.hold_steps):
            target = start + (goal - start) * min(1, (step + 1) / grasp.ramp_steps)
            for joint, angle in zip(lift.right.active_joints, target, strict=True):
                joint.set_drive_target(angle)
            lift.scene.step()
            if stage == "close":
                touched = set()
                for contact in lift.scene.get_contacts():
                    names = {body.entity.name for body in contact.bodies}
                    if lift.cube.name in names and any(np.linalg.norm(p.impulse) >
                            grasp.min_contact_impulse for p in contact.points):
                        touched.update(names.intersection(grasp.jaws))
                if touched == set(grasp.jaws):
                    return sorted(touched)
    if phase == "contact":
        raise RuntimeError("Both jaws did not contact the target")
    return []


def lit_scene(meshes, renderer, lights, offset=(0, 0, 0)):
    scene = {"type": "scene", **meshes,
             "integrator": {"type": "path", "max_depth": renderer.path_depth},
             "sky": {"type": "constant", "radiance": {"type": "rgb",
                     "value": list(renderer.environment_rgb)}}}
    for i, light in enumerate(lights):
        t = mi.ScalarTransform4f.look_at(origin=np.add(light.position_m, offset),
                target=np.add(renderer.aim_m, offset), up=[0, 1, 0])
        scene[f"light_{i}"] = {"type": "rectangle", "to_world": t @
            mi.ScalarTransform4f.scale([light.size_m[0]/2, light.size_m[1]/2, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": list(light.radiance)}}}
    return mi.load_dict(scene)


def capture(cfg):
    out = Path(cfg.output).resolve()
    print(f"Writing paired images to {out}", flush=True)
    configure_renderer(cfg.renderer.backend)
    lift = LiftScene(run=cfg)
    for _ in range(cfg.cube_settle_steps):
        lift.scene.step()
    contacts = advance_reference(lift, cfg)
    out.mkdir(parents=True, exist_ok=True)
    cameras = {"front": lift.front, "wrist": lift.wrist}
    state = {"reference_phase": cfg.reference_phase, "contact_jaws": contacts,
             "right_qpos": lift.right.qpos.tolist(), "left_qpos": lift.left.qpos.tolist(),
             "cube_to_world": lift.cube.pose.to_transformation_matrix().tolist(),
             "camera_to_world": {k: v.global_pose.to_transformation_matrix().tolist()
                                 for k, v in cameras.items()},
             "backend": mi.variant(), "mitsuba_version": mi.__version__, "seconds_per_pair": {}}
    raster = lift.images()
    for role, rgb in raster.items():
        write_rgb(out / f"raster-{role}.png", rgb)
    meshes = world_meshes(lift, cfg.renderer)
    sensors = {k: sensor(v) for k, v in cameras.items()}
    for family, lights in cfg.renderer.rigs.items():
        traced = lit_scene(meshes, cfg.renderer, lights)
        start = time.perf_counter()
        for role, camera in cameras.items():
            rgb = rgb_frame(traced, sensors[role], camera,
                            lift.front_map if role == "front" else None, cfg.renderer)
            write_rgb(out / f"{family}-{role}.png", rgb)
            if cfg.renderer.denoise_strength > 0:
                smooth = cv2.fastNlMeansDenoisingColored(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None,
                    cfg.renderer.denoise_strength, cfg.renderer.denoise_strength)
                write_rgb(out / f"{family}-{role}-denoised.png",
                          cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB))
        state["seconds_per_pair"][family] = time.perf_counter() - start
        print(f"Captured {family}", flush=True)
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    (out / "state.json").write_text(json.dumps(state, indent=2) + "\n")


def write_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overrides", nargs="*")
    capture(compose_run("reconstruct_lift", parser.parse_args().overrides))
