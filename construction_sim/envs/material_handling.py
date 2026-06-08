import sapien
import numpy as np
from mani_skill.utils.registration import register_env
from .base_material_handling import BaseMaterialHandlingEnv, ASSET_DIR


@register_env("MaterialHandling-v1", max_episode_steps=300)
class MaterialHandlingEnv(BaseMaterialHandlingEnv):
    """
    Fetch picks up a brick from the source zone (~0.6 m in front of robot)
    and delivers it to the green goal zone (~1.0 m further away in Y).
    Uses the OBJ mesh brick asset with a primitive fallback.
    """

    def _load_objects(self):
        mesh_path = ASSET_DIR / "meshes"    / "brick" / "brick.obj"
        coll_path = ASSET_DIR / "collision" / "brick_collision.obj"

        tex_dir = ASSET_DIR / "textures" / "brick_surface"
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        if color_file:
            mat.set_base_color_texture(sapien.render.RenderTexture2D(str(color_file)))
        else:
            mat.set_base_color(np.array([0.72, 0.35, 0.22, 1.0]))
        mat.roughness = 0.88
        mat.metallic  = 0.0

        builder = self.scene.create_actor_builder()
        if mesh_path.exists() and coll_path.exists():
            builder.add_visual_from_file(str(mesh_path), material=mat)
            builder.add_multiple_convex_collisions_from_file(str(coll_path))
        else:
            builder.add_box_visual(half_size=self.BRICK_HALF, material=mat)
            builder.add_box_collision(half_size=self.BRICK_HALF)

        self._target_object = builder.build(name="brick")