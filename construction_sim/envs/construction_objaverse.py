import json, sapien
import numpy as np
from pathlib import Path
from mani_skill.utils.registration import register_env
from .base_pick_place import BasePickPlaceEnv, ASSET_DIR

@register_env("ConstructionPickPlace-Objaverse-v1", max_episode_steps=200)
class ConstructionObjaverseEnv(BasePickPlaceEnv):

    def _load_objects(self):
        selections = {}
        sel_file = ASSET_DIR / "selections.json"
        if sel_file.exists():
            selections = json.loads(sel_file.read_text())
        rank = selections.get(self.obj_type, 0)

        tex_dir = ASSET_DIR / "textures" / (
            "brick_surface" if self.obj_type == "brick" else "metal")
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        if color_file:
            mat.set_base_color_texture(
                sapien.render.RenderTexture2D(str(color_file)))
        else:
            c = [0.72,0.35,0.22,1] if self.obj_type=="brick" else [0.6,0.6,0.65,1]
            mat.set_base_color(np.array(c))

        mesh_path = ASSET_DIR / "meshes" / self.obj_type / f"{self.obj_type}.obj"
        coll_path = ASSET_DIR / "collision" / f"{self.obj_type}_collision.obj"
        builder = self.scene.create_actor_builder()

        if rank > 0 and mesh_path.exists() and coll_path.exists():
            builder.add_visual_from_file(str(mesh_path), material=mat)
            builder.add_multiple_convex_collisions_from_file(str(coll_path))
        else:
            if self.obj_type == "brick":
                builder.add_box_visual(half_size=[0.105,0.05,0.0325], material=mat)
                builder.add_box_collision(half_size=[0.105,0.05,0.0325])
            else:
                builder.add_capsule_visual(radius=0.02, half_length=0.18, material=mat)
                builder.add_capsule_collision(radius=0.02, half_length=0.18)

        self._target_object = builder.build(name=f"obj_{self.obj_type}")
