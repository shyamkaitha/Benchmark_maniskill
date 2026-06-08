import sapien
import numpy as np
from pathlib import Path
from mani_skill.utils.registration import register_env
from .base_pick_place import BasePickPlaceEnv, ASSET_DIR

@register_env("ConstructionPickPlace-Primitive-v1", max_episode_steps=200)
class ConstructionPrimitiveEnv(BasePickPlaceEnv):

    DIMS = {
        "brick": {"type": "box",      "half": [0.105, 0.05, 0.0325]},
        "pipe":  {"type": "cylinder", "radius": 0.02, "half_length": 0.18},
    }

    def _load_objects(self):
        cfg = self.DIMS[self.obj_type]
        tex_dir = ASSET_DIR / "textures" / (
            "brick_surface" if self.obj_type == "brick" else "metal")
        mat = sapien.render.RenderMaterial()
        color_file  = next(tex_dir.glob("*Color*"),     None)
        rough_file  = next(tex_dir.glob("*Roughness*"), None)
        normal_file = next(tex_dir.glob("*Normal*"),    None)
        if color_file:
            mat.set_base_color_texture(
                sapien.render.RenderTexture2D(str(color_file)))
        else:
            c = [0.72,0.35,0.22,1] if self.obj_type=="brick" else [0.6,0.6,0.65,1]
            mat.set_base_color(np.array(c))
        if rough_file:
            mat.set_roughness_texture(
                sapien.render.RenderTexture2D(str(rough_file)))
        if normal_file:
            mat.set_normal_texture(
                sapien.render.RenderTexture2D(str(normal_file)))
        mat.roughness = 0.88 if self.obj_type == "brick" else 0.30
        mat.metallic  = 0.0  if self.obj_type == "brick" else 0.90

        builder = self.scene.create_actor_builder()
        if cfg["type"] == "box":
            builder.add_box_visual(half_size=cfg["half"], material=mat)
            builder.add_box_collision(half_size=cfg["half"])
        else:
            builder.add_capsule_visual(
                radius=cfg["radius"], half_length=cfg["half_length"], material=mat)
            builder.add_capsule_collision(
                radius=cfg["radius"], half_length=cfg["half_length"])

        self._target_object = builder.build(name=f"obj_{self.obj_type}")
