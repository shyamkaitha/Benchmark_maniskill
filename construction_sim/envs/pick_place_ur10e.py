from __future__ import annotations
from copy import deepcopy
import numpy as np
import torch
import sapien
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose as MSPose
from mani_skill.utils.registration import register_env
from .base_construction import BaseConstructionEnv, ASSET_DIR

_URDF_PATH = str(ASSET_DIR.parent / "assets" / "robots" / "ur10e_panda" / "ur10e_panda.urdf")
_ROBOT_Q   = np.array([0.7071, 0., 0., -0.7071], dtype=np.float32)   # -90 deg around Z


# ---------------------------------------------------------------------------
# UR10e + Panda-gripper robot agent
# ---------------------------------------------------------------------------

@register_agent()
class UR10ePanda(BaseAgent):
    uid = "ur10e_panda"
    urdf_path = _URDF_PATH
    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link=dict(
            panda_leftfinger=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
            panda_rightfinger=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
        ),
    )

    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0, 0.04, 0.04]),
            pose=sapien.Pose(p=[0, 0, 0]),
        )
    )

    arm_joint_names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]
    gripper_joint_names = ["panda_finger_joint1", "panda_finger_joint2"]
    ee_link_name = "panda_hand_tcp"

    arm_stiffness    = 1e3
    arm_damping      = 1e2
    arm_force_limit  = 100
    gripper_stiffness   = 1e3
    gripper_damping     = 1e2
    gripper_force_limit = 100

    @property
    def _controller_configs(self):
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None, upper=None,
            stiffness=self.arm_stiffness, damping=self.arm_damping,
            force_limit=self.arm_force_limit, normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1, upper=0.1,
            stiffness=self.arm_stiffness, damping=self.arm_damping,
            force_limit=self.arm_force_limit, use_delta=True,
        )
        arm_pd_ee_delta_pos = PDEEPosControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1, pos_upper=0.1,
            stiffness=self.arm_stiffness, damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name, urdf_path=self.urdf_path,
        )
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1, pos_upper=0.1,
            rot_lower=-0.1, rot_upper=0.1,
            stiffness=self.arm_stiffness, damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name, urdf_path=self.urdf_path,
        )
        arm_pd_ee_target_delta_pos  = deepcopy(arm_pd_ee_delta_pos)
        arm_pd_ee_target_delta_pos.use_target = True
        arm_pd_ee_target_delta_pose = deepcopy(arm_pd_ee_delta_pose)
        arm_pd_ee_target_delta_pose.use_target = True

        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=-0.01, upper=0.04,
            stiffness=self.gripper_stiffness, damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            mimic={"panda_finger_joint2": {"joint": "panda_finger_joint1"}},
        )

        return deepcopy_dict(dict(
            pd_joint_delta_pos=dict(arm=arm_pd_joint_delta_pos,  gripper=gripper_pd_joint_pos),
            pd_joint_pos      =dict(arm=arm_pd_joint_pos,        gripper=gripper_pd_joint_pos),
            pd_ee_delta_pos   =dict(arm=arm_pd_ee_delta_pos,     gripper=gripper_pd_joint_pos),
            pd_ee_delta_pose  =dict(arm=arm_pd_ee_delta_pose,    gripper=gripper_pd_joint_pos),
            pd_ee_target_delta_pos =dict(arm=arm_pd_ee_target_delta_pos,  gripper=gripper_pd_joint_pos),
            pd_ee_target_delta_pose=dict(arm=arm_pd_ee_target_delta_pose, gripper=gripper_pd_joint_pos),
        ))

    def _after_init(self):
        self.finger1_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "panda_leftfinger")
        self.finger2_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "panda_rightfinger")
        self.finger1pad_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "panda_leftfinger_pad")
        self.finger2pad_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "panda_rightfinger_pad")
        self.tcp = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.ee_link_name)

    def is_grasping(self, object: Actor, min_force=0.5, max_angle=85):
        l_contact = self.scene.get_pairwise_contact_forces(self.finger1_link, object)
        r_contact = self.scene.get_pairwise_contact_forces(self.finger2_link, object)
        lforce = torch.linalg.norm(l_contact, axis=1)
        rforce = torch.linalg.norm(r_contact, axis=1)
        ldirection =  self.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        rdirection = -self.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        langle = common.compute_angle_between(ldirection, l_contact)
        rangle = common.compute_angle_between(rdirection, r_contact)
        lflag = torch.logical_and(lforce >= min_force, torch.rad2deg(langle) <= max_angle)
        rflag = torch.logical_and(rforce >= min_force, torch.rad2deg(rangle) <= max_angle)
        return torch.logical_and(lflag, rflag)

    def is_static(self, threshold: float = 0.2):
        qvel = self.robot.get_qvel()[..., :-2]
        return torch.max(torch.abs(qvel), 1)[0] <= threshold

    @property
    def tcp_pos(self):
        return self.tcp.pose.p

    @property
    def tcp_pose(self):
        return self.tcp.pose


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

@register_env("ConstructionPickPlace-UR10e-v1", max_episode_steps=200)
class PickPlaceUR10eEnv(BaseConstructionEnv):
    """Pick-and-place task for UR10e + Panda gripper.
    Same scene layout as ConstructionPickPlace-Primitive-v1."""

    SUPPORTED_ROBOTS = ["ur10e_panda"]
    agent: UR10ePanda

    SOURCE_ZONE_CENTER = np.array([ 0.00, -0.40, 0.0])
    SOURCE_ZONE_RADIUS = 0.10
    BIN_CENTER         = np.array([-0.35, -0.40, 0.0])
    BIN_INTERIOR       = np.array([ 0.25,  0.20, 0.15])

    DIMS = {
        "brick": {"type": "box",      "half": [0.105, 0.05, 0.0325]},
        "pipe":  {"type": "cylinder", "radius": 0.02, "half_length": 0.18},
    }

    def __init__(self, *args, robot_uids="ur10e_panda", obj_type: str = "brick", **kwargs):
        assert obj_type in ["brick", "pipe"]
        self.obj_type = obj_type
        self._success_steps = 0
        self._ee_link = None
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _get_ee_pos(self) -> torch.Tensor:
        if self._ee_link is None:
            self._ee_link = sapien_utils.get_obj_by_name(
                self.agent.robot.get_links(), self.agent.ee_link_name)
        return self._ee_link.pose.p

    # ---------------------------------------------------------------- scene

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
            ([bx/2, by/2, t/2],  [0,      0,     -bz/2]),
            ([t/2,  by/2, bz/2], [ bx/2,  0,      0   ]),
            ([t/2,  by/2, bz/2], [-bx/2,  0,      0   ]),
            ([bx/2, t/2,  bz/2], [0,      by/2,   0   ]),
            ([bx/2, t/2,  bz/2], [0,     -by/2,   0   ]),
        ]
        builder = self.scene.create_actor_builder()
        for half_ext, offset in panels:
            pose = sapien.Pose(p=offset)
            builder.add_box_visual(pose=pose, half_size=half_ext, material=mat)
            builder.add_box_collision(pose=pose, half_size=half_ext)
        self._bin = builder.build_static(name="target_bin")
        self._bin.set_pose(sapien.Pose(p=self.BIN_CENTER))

    def _load_objects(self):
        cfg = self.DIMS[self.obj_type]
        tex_dir = ASSET_DIR / "textures" / (
            "brick_surface" if self.obj_type == "brick" else "metal")
        mat = sapien.render.RenderMaterial()
        color_file  = next(tex_dir.glob("*Color*"),     None)
        rough_file  = next(tex_dir.glob("*Roughness*"), None)
        normal_file = next(tex_dir.glob("*Normal*"),    None)
        if color_file:
            mat.set_base_color_texture(sapien.render.RenderTexture2D(str(color_file)))
        else:
            c = [0.72, 0.35, 0.22, 1] if self.obj_type == "brick" else [0.6, 0.6, 0.65, 1]
            mat.set_base_color(np.array(c))
        if rough_file:
            mat.set_roughness_texture(sapien.render.RenderTexture2D(str(rough_file)))
        if normal_file:
            mat.set_normal_texture(sapien.render.RenderTexture2D(str(normal_file)))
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

    # ---------------------------------------------------------------- episode

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            super()._initialize_episode(env_idx, options)
            self._success_steps = 0
            b = len(env_idx)

            rq = torch.tensor(_ROBOT_Q).expand(b, 4)
            rp = torch.zeros(b, 3)
            self.agent.robot.set_pose(MSPose.create_from_pq(rp, rq))

            rest_qpos = torch.tensor(
                [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0, 0.04, 0.04],
                dtype=torch.float32,
            ).unsqueeze(0).expand(b, -1).to(self.device)
            self.agent.robot.set_qpos(rest_qpos)
            self.agent.robot.set_qvel(
                torch.zeros(self.agent.robot.max_dof, device=self.device).expand(b, -1)
            )

            xy  = (torch.rand(b, 2) * 2 - 1) * self.SOURCE_ZONE_RADIUS
            yaw = torch.rand(b) * (2 * torch.pi)
            pos = torch.tensor(
                self.SOURCE_ZONE_CENTER, dtype=torch.float32).expand(b, 3).clone()
            pos[:, :2] += xy
            pos[:, 2]   = 0.05
            half = yaw / 2
            qs = torch.stack([torch.cos(half), torch.zeros(b),
                              torch.zeros(b), torch.sin(half)], dim=1)
            self._target_object.set_pose(MSPose.create_from_pq(pos, qs))

    # ---------------------------------------------------------------- task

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
        return torch.tensor(
            1.0 if info.get("success") else 0.0,
            device=self.device, dtype=torch.float32,
        ).expand(self.num_envs)

    def get_language_instruction(self):
        return f"Pick up the {self.obj_type} and place it in the bin."
