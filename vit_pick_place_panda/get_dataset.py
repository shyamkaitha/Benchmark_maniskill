import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive          # ensure primitive env is registered first
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose

import vit_env                              # registers ConstructionPickPlace-ViT-v1


# ------------------------------------------------------------------ parameters
# All values mirror bc_pick_place_panda/get_dataset.py exactly so the two
# pipelines are directly comparable.
n_demos          = 20
n_steps          = 500
action_magnitude = 0.08
RENDER           = True

# ---- fixed brick spawn ----
BRICK_POS = np.array([0.0, -0.35, 0.05])

# ---- task landmarks ----
BIN_CENTER   = np.array([-0.35, -0.40, 0.0])
CARRY_TARGET = BIN_CENTER + np.array([0.0, 0.0, 0.20])

# ---- phase thresholds ----
PREGRASP_THRESH = 0.03
DESCEND_THRESH  = 0.025
GRASP_STEPS     = 20
LIFT_Z          = 0.40
CARRY_THRESH    = 0.04


def proportional_delta(target, current, mag):
    diff  = target - current
    norm  = np.linalg.norm(diff)
    speed = min(mag, norm)
    if norm < 1e-6:
        return np.zeros(3), 0.0
    return diff / norm * speed, norm


def world_to_base(v):
    """World-frame delta → robot base frame (Panda base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


# ------------------------------------------------------------------ environment
# obs_mode="rgb" → env.get_obs() returns sensor_data with 224x224 RGB images
env = gym.make(
    "ConstructionPickPlace-ViT-v1",
    render_mode="human" if RENDER else None,
    obs_mode="rgb",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

# ------------------------------------------------------------------ collect demos
all_images  = []   # each entry: (224, 224, 3) uint8 numpy array
all_actions = []   # each entry: (4,)           float32 numpy array  [dx, dy, dz, grip]

for demo_idx in range(n_demos):

    env.reset()
    uw = env.unwrapped

    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    pregrasp_pos = BRICK_POS + np.array([0.0, 0.0, 0.15])
    grasp_pos    = BRICK_POS.copy()

    phase       = "PREGRASP"
    grasp_count = 0

    for t in range(n_steps):

        # --- capture RGB image of the CURRENT physics state ---
        # uw.get_obs() triggers a render pass so the image reflects the pose
        # set by set_pose() above (unlike the obs returned by env.reset()).
        # Must call on uw (unwrapped) — the gym TimeLimitWrapper does not
        # expose get_obs().
        obs = uw.get_obs()
        rgb = obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()
        # rgb shape: (224, 224, 3), dtype: uint8, values: [0, 255]

        # --- read state for scripted controller ---
        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()
        gripper_q = uw.agent.robot.get_qpos()[0, -1].cpu().item()

        # --- 6-phase scripted policy (identical to bc_pick_place_panda) ---
        if phase == "PREGRASP":
            delta_world, dist = proportional_delta(pregrasp_pos, ee_pos, action_magnitude)
            gripper_cmd = 1.0
            if dist < PREGRASP_THRESH:
                phase = "DESCEND"

        elif phase == "DESCEND":
            target = np.array([ee_pos[0], ee_pos[1], grasp_pos[2]])
            delta_world, dist = proportional_delta(target, ee_pos, action_magnitude)
            gripper_cmd = 1.0
            if dist < DESCEND_THRESH:
                phase = "GRASP"
                grasp_count = 0

        elif phase == "GRASP":
            delta_world = np.zeros(3)
            gripper_cmd = -1.0
            grasp_count += 1
            if grasp_count >= GRASP_STEPS:
                phase = "LIFT"

        elif phase == "LIFT":
            target = np.array([pregrasp_pos[0], pregrasp_pos[1], LIFT_Z])
            delta_world, _ = proportional_delta(target, ee_pos, action_magnitude)
            gripper_cmd = -1.0
            if ee_pos[2] >= LIFT_Z - 0.06:
                phase = "CARRY"

        elif phase == "CARRY":
            delta_world, _ = proportional_delta(CARRY_TARGET, ee_pos, action_magnitude)
            gripper_cmd = -1.0
            xy_dist = np.linalg.norm(ee_pos[:2] - BIN_CENTER[:2])
            if xy_dist < 0.05 and ee_pos[2] > 0.09:
                phase = "RELEASE"

        else:  # RELEASE
            delta_world = np.zeros(3)
            gripper_cmd = 1.0

        print(f"  step {t:3d} | {phase:<10} | ee_z={ee_pos[2]:.3f} | gripper_q={gripper_q:.3f}")

        # --- store (image, action) pair ---
        all_images.append(rgb)
        all_actions.append(np.array(delta_world.tolist() + [gripper_cmd], dtype=np.float32))

        # --- execute action ---
        action_3d          = world_to_base(delta_world)
        full_action        = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3] = action_3d
        full_action[0, 6]  = gripper_cmd

        env.step(full_action)
        if RENDER:
            env.render()

        info = uw.evaluate()
        if info["success"].any():
            print(f"  demo {demo_idx + 1}: SUCCESS at step {t}!")
            break

    print(f"demo {demo_idx + 1}/{n_demos} | phase={phase} | pairs so far: {len(all_images)}")

env.close()

# ------------------------------------------------------------------ save dataset
# numpy compressed format instead of pickle: images are large arrays that
# compress much better with npz than raw pickle (typically 3-5x smaller).
images_arr  = np.stack(all_images,  axis=0)   # (N, 224, 224, 3) uint8
actions_arr = np.stack(all_actions, axis=0)   # (N, 4) float32

np.savez_compressed("dataset.npz", images=images_arr, actions=actions_arr)
print(f"\ndataset saved: {len(all_images)} image-action pairs")
print(f"  images : {images_arr.shape}  dtype={images_arr.dtype}")
print(f"  actions: {actions_arr.shape}  dtype={actions_arr.dtype}")
