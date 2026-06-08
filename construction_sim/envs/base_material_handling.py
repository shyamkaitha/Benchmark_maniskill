from __future__ import annotations
import numpy as np
import torch
import sapien
from mani_skill.agents.robots.fetch import Fetch
from mani_skill.utils.structs.pose import Pose as MSPose
from mani_skill.utils import sapien_utils
from mani_skill.utils.sapien_utils import look_at
from mani_skill.sensors.camera import CameraConfig
from .base_construction import BaseConstructionEnv, ASSET_DIR


class BaseMaterialHandlingEnv(BaseConstructionEnv):
    """
    Base for Fetch mobile-manipulator delivery tasks.
    Robot picks a brick from SOURCE_ZONE, carries it to GOAL_ZONE, places it down.
    Subclasses implement _load_objects().
    """
    SUPPORTED_ROBOTS = ["fetch"]
    agent: Fetch

    # Fetch starts at origin facing +X.
    # Source zone is directly in front (0.6 m in X).
    # Goal zone is 1.0 m away in Y from source.
    SOURCE_ZONE_CENTER = np.array([0.60,  0.00, 0.0])
    SOURCE_ZONE_RADIUS = 0.10
    GOAL_ZONE_CENTER   = np.array([0.60,  1.00, 0.0])
    GOAL_ZONE_RADIUS   = 0.20

    BRICK_HALF  = [0.105, 0.05, 0.0325]
    LIFT_HEIGHT = 0.10   # z threshold for "brick is being carried"

    def __init__(self, *args, robot_uids="fetch", **kwargs):
        self._success_steps = 0
        self._ee_link = None   # lazy-cached after scene loads
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------------ camera

    @property
    def _default_viewer_camera_configs(self):
        pose = look_at(eye=[-1.0, 0.5, 1.6], target=[0.6, 0.5, 0.0])
        return CameraConfig(
            uid="viewer", pose=pose, width=1920, height=1080,
            fov=np.pi / 2, near=0.01, far=100, shader_pack="default",
        )

    # ------------------------------------------------------------------ scene

    def _load_scene_objects(self, options: dict):
        self._load_goal_zone()
        self._load_objects()

    def _load_goal_zone(self):
        mat = sapien.render.RenderMaterial()
        mat.set_base_color(np.array([0.15, 0.85, 0.15, 1.0]))  # bright green
        mat.roughness = 0.9
        mat.metallic  = 0.0
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[self.GOAL_ZONE_RADIUS, self.GOAL_ZONE_RADIUS, 0.004],
            material=mat)
        self._goal_zone = builder.build_static(name="goal_zone")
        self._goal_zone.set_pose(sapien.Pose(p=self.GOAL_ZONE_CENTER))

    def _load_objects(self):
        raise NotImplementedError

    # ------------------------------------------------------------------ helpers

    def _get_ee_pos(self) -> torch.Tensor:
        if self._ee_link is None:
            self._ee_link = sapien_utils.get_obj_by_name(
                self.agent.robot.get_links(), self.agent.ee_link_name)
        return self._ee_link.pose.p  # [num_envs, 3]

    # ------------------------------------------------------------------ episode

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            super()._initialize_episode(env_idx, options)
            self._success_steps = 0
            b = len(env_idx)

            # Fetch at origin, identity rotation
            rp = torch.zeros(b, 3)
            rq = torch.zeros(b, 4)
            rq[:, 0] = 1.0
            self.agent.robot.set_pose(MSPose.create_from_pq(rp, rq))

            # Reset arm joints to the rest keyframe so every episode starts
            # from the same configuration (base env reset() does not reset qpos).
            rest_qpos = torch.tensor(
                [0, 0, 0, 0.386, 0, -0.370, 0.562, -1.032, 0.695, 0.955,
                 -0.1, 2.077, 0, 0.015, 0.015],
                dtype=torch.float32,
            ).unsqueeze(0).expand(b, -1).to(self.device)
            self.agent.robot.set_qpos(rest_qpos)
            self.agent.robot.set_qvel(
                torch.zeros(self.agent.robot.max_dof, device=self.device).expand(b, -1)
            )

            # Random brick spawn near source zone
            xy  = (torch.rand(b, 2) * 2 - 1) * self.SOURCE_ZONE_RADIUS
            yaw = torch.rand(b) * (2 * torch.pi)
            pos = torch.tensor(self.SOURCE_ZONE_CENTER, dtype=torch.float32).expand(b, 3).clone()
            pos[:, :2] += xy
            pos[:, 2]   = self.BRICK_HALF[2]
            half = yaw / 2
            qs = torch.stack([torch.cos(half), torch.zeros(b),
                              torch.zeros(b), torch.sin(half)], dim=1)
            self._target_object.set_pose(MSPose.create_from_pq(pos, qs))

    # ------------------------------------------------------------------ task logic

    def evaluate(self):
        brick_pos   = self._target_object.pose.p                          # [N, 3]
        goal_center = torch.tensor(self.GOAL_ZONE_CENTER,
                                   device=brick_pos.device, dtype=brick_pos.dtype)
        dist_xy     = (brick_pos[:, :2] - goal_center[:2]).norm(dim=-1)
        in_zone     = (dist_xy < self.GOAL_ZONE_RADIUS) & (brick_pos[:, 2] < 0.10)
        gripper_open = self.agent.robot.get_qpos()[:, -1] > 0.035

        if (in_zone & gripper_open).all():
            self._success_steps += 1
        else:
            self._success_steps = 0
        success = torch.full((self.num_envs,), self._success_steps >= 5,
                             device=brick_pos.device, dtype=torch.bool)
        return {"success": success, "in_zone": in_zone, "gripper_open": gripper_open}

    def compute_normalized_dense_reward(self, obs, action, info):
        brick_pos   = self._target_object.pose.p                          # [N, 3]
        ee_pos      = self._get_ee_pos()                                  # [N, 3]
        goal_center = torch.tensor(self.GOAL_ZONE_CENTER,
                                   device=brick_pos.device, dtype=brick_pos.dtype)

        # Stage 1 — reach: guide gripper to brick
        d_reach  = (ee_pos - brick_pos).norm(dim=-1)
        r_reach  = 1.0 - torch.tanh(5.0 * d_reach)

        # Stage 2 — lift: brick above floor
        lifted   = (brick_pos[:, 2] > self.LIFT_HEIGHT).float()
        r_lift   = lifted

        # Stage 3 — carry: 2-D distance to goal (only scored while lifted)
        d_carry  = (brick_pos[:, :2] - goal_center[:2]).norm(dim=-1)
        r_carry  = (1.0 - torch.tanh(3.0 * d_carry)) * lifted

        # Stage 4 — place: brick resting inside goal zone
        in_zone  = info.get("in_zone",
                            torch.zeros(self.num_envs, device=brick_pos.device, dtype=torch.bool))
        r_place  = in_zone.float()

        # Stage 5 — release: open gripper at goal zone
        g_open   = info.get("gripper_open",
                            torch.zeros(self.num_envs, device=brick_pos.device, dtype=torch.bool))
        r_release = (in_zone & g_open).float()

        return 0.20 * r_reach + 0.20 * r_lift + 0.30 * r_carry + 0.15 * r_place + 0.15 * r_release

    def get_language_instruction(self):
        return "Pick up the brick and carry it to the green goal zone."