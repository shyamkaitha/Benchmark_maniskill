from __future__ import annotations
import numpy as np
import torch
import sapien
from mani_skill.agents.robots import Panda
from mani_skill.utils.structs.pose import Pose as MSPose
from mani_skill.utils import sapien_utils
from .base_construction import BaseConstructionEnv, ASSET_DIR

_ROBOT_Q = np.array([0.7071, 0., 0., -0.7071], dtype=np.float32)  # -90° around Z


class BasePickPlaceEnv(BaseConstructionEnv):
    """
    Base for Panda pick-and-place tasks: bin target, object spawn, standard evaluate.
    Subclasses implement _load_objects().
    """
    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    SOURCE_ZONE_CENTER = np.array([ 0.00, -0.40, 0.0])
    SOURCE_ZONE_RADIUS = 0.10
    BIN_CENTER         = np.array([-0.35, -0.40, 0.0])
    BIN_INTERIOR       = np.array([ 0.25,  0.20, 0.15])

    def __init__(self, *args, robot_uids="panda", obj_type: str = "brick", **kwargs):
        assert obj_type in ["brick", "pipe"]
        self.obj_type = obj_type
        self._success_steps = 0
        self._ee_link = None
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _get_ee_pos(self) -> torch.Tensor:
        if self._ee_link is None:
            self._ee_link = sapien_utils.get_obj_by_name(
                self.agent.robot.get_links(), self.agent.ee_link_name)
        return self._ee_link.pose.p  # [num_envs, 3]

    # ------------------------------------------------------------------ scene

    def _load_scene_objects(self, options: dict):
        self._load_bin()
        self._load_objects()

    def _load_bin(self):
        bx, by, bz = self.BIN_INTERIOR
        t = 0.005
        tex_dir = ASSET_DIR / "textures" / "metal"
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        if color_file:
            mat.set_base_color_texture(sapien.render.RenderTexture2D(str(color_file)))
        else:
            mat.set_base_color(np.array([0.55, 0.55, 0.55, 1.0]))
        mat.metallic  = 0.85
        mat.roughness = 0.35
        panels = [
            ([bx/2, by/2, t/2],  [0,     0,      -bz/2]),
            ([t/2,  by/2, bz/2], [ bx/2, 0,       0   ]),
            ([t/2,  by/2, bz/2], [-bx/2, 0,       0   ]),
            ([bx/2, t/2,  bz/2], [0,     by/2,    0   ]),
            ([bx/2, t/2,  bz/2], [0,    -by/2,    0   ]),
        ]
        builder = self.scene.create_actor_builder()
        for half_ext, offset in panels:
            pose = sapien.Pose(p=offset)
            builder.add_box_visual(pose=pose, half_size=half_ext, material=mat)
            builder.add_box_collision(pose=pose, half_size=half_ext)
        self._bin = builder.build_static(name="target_bin")
        self._bin.set_pose(sapien.Pose(p=self.BIN_CENTER))

    def _load_objects(self):
        raise NotImplementedError

    # ------------------------------------------------------------------ episode

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            super()._initialize_episode(env_idx, options)
            self._success_steps = 0
            b = len(env_idx)

            rq = torch.tensor(_ROBOT_Q).expand(b, 4)
            rp = torch.zeros(b, 3)
            self.agent.robot.set_pose(MSPose.create_from_pq(rp, rq))

            # Reset arm joints to rest keyframe so every episode starts identically.
            rest_qpos = torch.tensor(
                [0.0, np.pi / 8, 0.0, -np.pi * 5 / 8, 0.0, np.pi * 3 / 4, np.pi / 4, 0.04, 0.04],
                dtype=torch.float32,
            ).unsqueeze(0).expand(b, -1).to(self.device)
            self.agent.robot.set_qpos(rest_qpos)
            self.agent.robot.set_qvel(
                torch.zeros(self.agent.robot.max_dof, device=self.device).expand(b, -1)
            )

            xy  = (torch.rand(b, 2) * 2 - 1) * self.SOURCE_ZONE_RADIUS
            yaw = torch.rand(b) * (2 * torch.pi)
            pos = torch.tensor(self.SOURCE_ZONE_CENTER, dtype=torch.float32).expand(b, 3).clone()
            pos[:, :2] += xy
            pos[:, 2]   = 0.05
            half = yaw / 2
            qs = torch.stack([torch.cos(half), torch.zeros(b),
                              torch.zeros(b), torch.sin(half)], dim=1)
            self._target_object.set_pose(MSPose.create_from_pq(pos, qs))

    # ------------------------------------------------------------------ task logic

    def evaluate(self):
        obj_pos = self._target_object.pose.p
        low  = torch.tensor(self.BIN_CENTER - self.BIN_INTERIOR / 2,
                            device=obj_pos.device, dtype=obj_pos.dtype)
        high = torch.tensor(self.BIN_CENTER + self.BIN_INTERIOR / 2,
                            device=obj_pos.device, dtype=obj_pos.dtype)
        in_bin       = ((obj_pos >= low) & (obj_pos <= high)).all(dim=-1)
        gripper_open = self.agent.robot.get_qpos()[:, -1] > 0.035
        if (in_bin & gripper_open).all():
            self._success_steps += 1
        else:
            self._success_steps = 0
        success = torch.full((self.num_envs,), self._success_steps >= 5,
                             device=obj_pos.device, dtype=torch.bool)
        return {"success": success, "object_in_bin": in_bin, "gripper_open": gripper_open}

    def compute_normalized_dense_reward(self, obs, action, info):
        return torch.tensor(1.0 if info.get("success") else 0.0,
                            device=self.device, dtype=torch.float32).expand(self.num_envs)

    def get_language_instruction(self):
        return f"Pick up the {self.obj_type} and place it in the bin."