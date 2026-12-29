"""Hydra composition for scripts and the measured Track 1 station dimensions."""

from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf

from so101.config import compose_run


@dataclass
class Layout:
    table_rgb: list[float]
    tape_rgb: list[float]
    tape_center_z_m: float
    crossbar_center_z_m: float
    tape_thickness_m: float
    table_depth_m: float
    working_width_m: float
    beyond_divider_m: float
    table_thickness_m: float
    tape_width_m: float
    near_boundary_m: float
    clear_depth_m: float
    clear_widths_right_to_left_m: list[float]
    mount_edge_margin_m: float
    mount_width_m: float
    root_forward_m: float
    root_height_m: float

    table_asset: str | None = None

    @property
    def rail_centers(self):
        widths = self.clear_widths_right_to_left_m
        if len(widths) != 3:
            raise ValueError("The station needs three clear zone widths")
        tape = self.tape_width_m
        # Center the taped rectangle within the working section.
        centers = [(self.working_width_m - sum(widths) - 3 * tape) / 2]
        for width in widths:
            centers.append(centers[-1] + tape + width)
        return centers

    @property
    def zones(self):
        near = self.near_boundary_m + self.tape_width_m
        far = near + self.clear_depth_m
        rails = self.rail_centers
        half_tape = self.tape_width_m / 2
        return {name: ((near, right + half_tape), (far, left - half_tape))
                for name, right, left in zip(("right", "middle", "left"), rails[:-1], rails[1:], strict=True)}

    @property
    def right_zone(self):
        return self.zones["right"]


@dataclass
class CameraRig:
    near_m: float
    far_m: float
    projection_alpha: float
    wrist_link: str
    bracket_x_m: float
    bracket_half_m: list[float]
    bracket_rgb: list[float]
    board_x_m: float
    board_half_m: list[float]
    board_rgb: list[float]
    wrist_lens_radius_m: float
    wrist_lens_half_length_m: float
    wrist_lens_rgb: list[float]
    boom_rgb: list[float]
    foot_half_m: list[float]
    elbow_xz_m: list[float]
    tip_above_lens_m: float
    bar_offset_m: float
    bar_half_yz_m: list[float]
    housing_above_lens_m: float
    housing_half_m: list[float]
    front_lens_radius_m: float
    front_lens_half_length_m: float
    front_lens_rgb: list[float]


@dataclass
class Cameras:
    rig: CameraRig
    width_px: int
    height_px: int
    wrist_fovy_deg: float
    front_from_near_m: float
    front_from_left_m: float
    front_height_m: float
    front_orientation_wxyz: list[float]
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    distortion: list[float]
    wrist_board_texture: str | None = None
    front_edge_radius_px: float | None = None
    front_viewpoint_delta_m: list[float] | None = None
    show_wrist_board: bool = False
    high_fidelity: bool = False
    response: dict | None = None
    visual_profile: str | None = None


@dataclass
class Station:
    layout: Layout
    cameras: Cameras
    objects: DictConfig
    arm: DictConfig
    scene: DictConfig


def station_from(config):
    layout = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Layout), config.layout))
    # Resolve task-specific pose references while the setup is still attached.
    camera_values = OmegaConf.to_container(config.cameras, resolve=True)
    camera = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Cameras), camera_values))
    return Station(layout, camera, config.objects, config.arm, config.scene)


def default_station():
    return station_from(compose_run("render_lift").setup)
