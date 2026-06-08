from __future__ import annotations
import numpy as np
import sapien
from pathlib import Path
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.sapien_utils import look_at
from mani_skill.sensors.camera import CameraConfig

ASSET_DIR = Path(__file__).parent.parent / "assets"


class BaseConstructionEnv(BaseEnv):
    """
    Thin shared base for all construction task environments.
    Provides: floor, lighting, viewer camera.
    Subclasses implement _load_scene_objects() and all task logic.
    """

    @property
    def _default_viewer_camera_configs(self):
        pose = look_at(eye=[-1.0, -1.3, 0.9], target=[0.0, -0.35, 0.2])
        return CameraConfig(
            uid="viewer", pose=pose, width=1920, height=1080,
            fov=np.pi / 2, near=0.01, far=100, shader_pack="default",
        )

    def _load_scene(self, options: dict):
        self._load_floor()
        self._load_scene_objects(options)
        self._setup_lighting()

    def _load_floor(self):
        tex_dir = ASSET_DIR / "textures" / "concrete"
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        rough_file  = next(tex_dir.glob("*Roughness*"), None)
        if color_file:
            mat.set_base_color_texture(sapien.render.RenderTexture2D(str(color_file)))
        if rough_file:
            mat.set_roughness_texture(sapien.render.RenderTexture2D(str(rough_file)))
        mat.roughness = 0.92
        mat.metallic  = 0.0
        builder = self.scene.create_actor_builder()
        builder.add_plane_visual(
            pose=sapien.Pose(p=[0, 0, 0], q=[0.7071, 0, -0.7071, 0]),
            scale=np.array([10, 10, 1], dtype=np.float32), material=mat)
        builder.add_plane_collision(
            pose=sapien.Pose(p=[0, 0, 0], q=[0.7071, 0, -0.7071, 0]))
        self._floor = builder.build_static(name="floor")

    def _load_scene_objects(self, options: dict):
        raise NotImplementedError

    def _setup_lighting(self):
        self.scene.set_ambient_light([0.4, 0.4, 0.4])
        self.scene.add_directional_light(
            direction=[-0.5, -0.5, -1.0], color=[1.0, 0.95, 0.85], shadow=True)