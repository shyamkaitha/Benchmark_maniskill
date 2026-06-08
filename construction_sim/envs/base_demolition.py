from __future__ import annotations
import numpy as np
import torch
import sapien
from mani_skill.agents.robots.panda.panda_stick import PandaStick
from mani_skill.utils.structs.pose import Pose as MSPose
from mani_skill.utils import sapien_utils
from mani_skill.utils.sapien_utils import look_at
from mani_skill.sensors.camera import CameraConfig
from .base_construction import BaseConstructionEnv, ASSET_DIR


class BaseDemolitionEnv(BaseConstructionEnv):
    """
    Base for PandaStick demolition tasks.
    Robot swings its stick into a freestanding brick wall and knocks it down.
    Subclasses may override wall parameters; all task logic lives here.

    Success requires two conditions to both be true:
      1. Hit confirmed  — pairwise contact force between stick TCP and any brick
                         exceeds FORCE_THRESHOLD (Newtons).
      2. Wall collapsed — at least SUCCESS_BRICK_FRACTION of bricks have moved
                         more than BRICK_DISPLACEMENT_THRESHOLD from their
                         initial positions.
    Both conditions must hold for SUCCESS_HOLD_STEPS consecutive steps.
    """
    SUPPORTED_ROBOTS = ["panda_stick"]
    agent: PandaStick

    WALL_CENTER               = np.array([0.0, 0.6, 0.0])
    BRICK_HALF                = np.array([0.105, 0.05, 0.0325])
    WALL_COLS                 = 3
    WALL_ROWS                 = 3
    FORCE_THRESHOLD           = 50.0   # Newtons
    BRICK_DISPLACEMENT_THRESHOLD = 0.10  # metres
    SUCCESS_BRICK_FRACTION    = 0.5    # fraction of wall that must collapse
    SUCCESS_HOLD_STEPS        = 3

    def __init__(self, *args, robot_uids="panda_stick", **kwargs):
        self._success_steps    = 0
        self._hit_confirmed    = None   # bool tensor [num_envs], init on first episode
        self._initial_brick_pos = None  # float tensor [num_bricks, num_envs, 3]
        self._stick_tcp        = None   # lazy-cached Link for contact queries
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------------ camera

    @property
    def _default_viewer_camera_configs(self):
        pose = look_at(eye=[-1.2, -0.4, 1.2], target=[0.0, 0.6, 0.1])
        return CameraConfig(
            uid="viewer", pose=pose, width=1920, height=1080,
            fov=np.pi / 2, near=0.01, far=100, shader_pack="default",
        )

    # ------------------------------------------------------------------ scene

    def _load_scene_objects(self, options: dict):
        self._load_wall()

    def _load_wall(self):
        tex_dir = ASSET_DIR / "textures" / "brick_surface"
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        if color_file:
            mat.set_base_color_texture(sapien.render.RenderTexture2D(str(color_file)))
        else:
            mat.set_base_color(np.array([0.72, 0.35, 0.22, 1.0]))
        mat.roughness = 0.88
        mat.metallic  = 0.0

        self._bricks = []
        h  = self.BRICK_HALF
        cx, cy, _ = self.WALL_CENTER

        for row in range(self.WALL_ROWS):
            for col in range(self.WALL_COLS):
                # Stagger odd rows by half a brick width for a realistic bond pattern
                x = (col - (self.WALL_COLS - 1) / 2.0) * 2 * h[0]
                if row % 2 == 1:
                    x += h[0]
                z = (row + 0.5) * 2 * h[2]
                builder = self.scene.create_actor_builder()
                builder.add_box_visual(half_size=h, material=mat)
                builder.add_box_collision(half_size=h)
                brick = builder.build(name=f"wall_brick_r{row}_c{col}")
                brick.set_pose(sapien.Pose(p=[cx + x, cy, z]))
                self._bricks.append(brick)

    # ------------------------------------------------------------------ helpers

    def _get_stick_tcp(self):
        if self._stick_tcp is None:
            self._stick_tcp = sapien_utils.get_obj_by_name(
                self.agent.robot.get_links(), self.agent.ee_link_name)
        return self._stick_tcp

    def _brick_world_positions(self) -> torch.Tensor:
        return torch.stack([b.pose.p for b in self._bricks], dim=0)  # [B, N, 3]

    # ------------------------------------------------------------------ episode

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            super()._initialize_episode(env_idx, options)
            self._success_steps = 0
            b = len(env_idx)

            # PandaStick at origin, identity rotation
            rp = torch.zeros(b, 3)
            rq = torch.zeros(b, 4)
            rq[:, 0] = 1.0
            self.agent.robot.set_pose(MSPose.create_from_pq(rp, rq))

            # Reset every brick to its wall position for the resetting envs
            h  = self.BRICK_HALF
            cx, cy, _ = self.WALL_CENTER
            for idx, brick in enumerate(self._bricks):
                row = idx // self.WALL_COLS
                col = idx %  self.WALL_COLS
                x = (col - (self.WALL_COLS - 1) / 2.0) * 2 * h[0]
                if row % 2 == 1:
                    x += h[0]
                z = (row + 0.5) * 2 * h[2]
                pos = torch.tensor([[cx + x, cy, z]], dtype=torch.float32,
                                   device=self.device).expand(b, 3)
                q_id = torch.zeros(b, 4, device=self.device)
                q_id[:, 0] = 1.0
                brick.set_pose(MSPose.create_from_pq(pos, q_id))

            # Snapshot initial positions after the reset (used for displacement check)
            self._initial_brick_pos = self._brick_world_positions().clone()  # [B, N, 3]

            # Initialise or reset the per-env hit-confirmed flag
            if self._hit_confirmed is None:
                self._hit_confirmed = torch.zeros(
                    self.num_envs, device=self.device, dtype=torch.bool)
            else:
                self._hit_confirmed[env_idx] = False

    # ------------------------------------------------------------------ task logic

    def evaluate(self):
        if self._initial_brick_pos is None:
            dummy = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            return {"success": dummy, "hit_confirmed": dummy,
                    "num_displaced": torch.zeros(self.num_envs, device=self.device),
                    "enough_displaced": dummy}

        # --- displacement check ---
        current  = self._brick_world_positions()                    # [B, N, 3]
        disp     = (current - self._initial_brick_pos).norm(dim=-1) # [B, N]
        n_disp   = (disp > self.BRICK_DISPLACEMENT_THRESHOLD).sum(dim=0)  # [N]
        n_needed = int(len(self._bricks) * self.SUCCESS_BRICK_FRACTION)
        enough_displaced = n_disp >= n_needed                       # [N]

        # --- contact force check (pairwise: stick TCP vs each brick) ---
        tcp = self._get_stick_tcp()
        for brick in self._bricks:
            force_vec = self.scene.get_pairwise_contact_forces(tcp, brick)  # [N, 3]
            force_mag = force_vec.norm(dim=-1)                               # [N]
            self._hit_confirmed |= force_mag > self.FORCE_THRESHOLD

        condition = self._hit_confirmed & enough_displaced
        if condition.all():
            self._success_steps += 1
        else:
            self._success_steps = 0
        success = torch.full((self.num_envs,), self._success_steps >= self.SUCCESS_HOLD_STEPS,
                             device=current.device, dtype=torch.bool)
        return {
            "success":         success,
            "hit_confirmed":   self._hit_confirmed,
            "num_displaced":   n_disp.float(),
            "enough_displaced": enough_displaced,
        }

    def compute_normalized_dense_reward(self, obs, action, info):
        tcp      = self._get_stick_tcp()
        ee_pos   = tcp.pose.p                                        # [N, 3]
        wall_center = torch.tensor(self.WALL_CENTER,
                                   device=ee_pos.device, dtype=ee_pos.dtype)

        # Stage 1 — approach: guide EE toward wall centre
        d_approach = (ee_pos - wall_center).norm(dim=-1)
        r_approach = 1.0 - torch.tanh(5.0 * d_approach)

        # Stage 2 — hit: latched once force threshold exceeded
        r_hit = info.get("hit_confirmed",
                         torch.zeros(self.num_envs, device=ee_pos.device,
                                     dtype=torch.bool)).float()

        # Stage 3 — collapse: fraction of bricks displaced
        n_disp = info.get("num_displaced",
                          torch.zeros(self.num_envs, device=ee_pos.device))
        r_collapse = n_disp / len(self._bricks)

        return 0.30 * r_approach + 0.30 * r_hit + 0.40 * r_collapse

    def get_language_instruction(self):
        return "Swing the stick into the wall to knock down the bricks."