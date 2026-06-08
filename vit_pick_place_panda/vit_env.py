import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive          # registers ConstructionPickPlace-Primitive-v1
from envs.construction_primitive import ConstructionPrimitiveEnv

from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env


@register_env("ConstructionPickPlace-ViT-v1", max_episode_steps=200)
class ViTPickPlaceEnv(ConstructionPrimitiveEnv):
    """
    Identical to ConstructionPickPlace-Primitive-v1 but adds a fixed-mount
    RGB sensor camera (224x224) so the environment works with obs_mode="rgb".

    Camera eye/target match the GUI viewer angle in base_construction.py so
    the policy sees the same view a human would when inspecting the scene.
    """

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(
            eye=[-1.0, -1.3, 0.9],
            target=[0.0, -0.35, 0.2],
        )
        return [CameraConfig("base_camera", pose, 224, 224, np.pi / 2, 0.01, 100)]
