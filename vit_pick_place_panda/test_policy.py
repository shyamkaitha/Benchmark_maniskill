import sys
import os
import time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive          # ensure primitive env is registered first
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose

import vit_env                              # registers ConstructionPickPlace-ViT-v1
from models import ViTPolicyTiny


# ------------------------------------------------------------------ config
# Must match the PRETRAINED flag used in train_policy.py
PRETRAINED   = False
WEIGHTS_FILE = "model_weights_pretrained" if PRETRAINED else "model_weights"

n_tests    = 10
n_steps    = 500
control_dt = 1.0 / 30.0

BIN_CENTER     = np.array([-0.35, -0.40, 0.0])
REACH_THRESH   = 0.09
GRIPPER_CLOSED = 0.02
LIFT_Z         = 0.28
CARRY_THRESH   = 0.06
LOWER_DONE_Z   = 0.11


def world_to_base(v):
    """World-frame delta → robot base frame (Panda base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


# ------------------------------------------------------------------ environment
env = gym.make(
    "ConstructionPickPlace-ViT-v1",
    render_mode="human",
    obs_mode="rgb",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

# ------------------------------------------------------------------ load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Always construct without pretrained=True here — we load trained weights below
model = ViTPolicyTiny(action_dim=4, pretrained=False)
model.load_state_dict(torch.load(WEIGHTS_FILE, weights_only=True))
model.to(device)
model.eval()

# ------------------------------------------------------------------ test loop
for test_idx in range(n_tests):

    env.reset()
    uw = env.unwrapped

    # Match the exact brick pose used during data collection
    _pos  = torch.tensor([[0.0, -0.35, 0.05]], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    print(f"\n--- episode {test_idx + 1}/{n_tests} ---")

    for t in range(n_steps):

        # --- display phase (heuristic, same as bc_pick_place_panda/test_policy.py) ---
        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()
        gripper_q = uw.agent.robot.get_qpos()[0, -1].cpu().item()

        dist_ee_brick = np.linalg.norm(ee_pos - brick_pos)
        dist_xy_bin   = np.linalg.norm(ee_pos[:2] - BIN_CENTER[:2])

        if dist_ee_brick > REACH_THRESH:
            phase = "REACH"
        elif gripper_q > GRIPPER_CLOSED:
            phase = "GRASP"
        elif ee_pos[2] < LIFT_Z:
            phase = "LIFT"
        elif dist_xy_bin > CARRY_THRESH:
            phase = "CARRY"
        elif ee_pos[2] > LOWER_DONE_Z:
            phase = "LOWER"
        else:
            phase = "RELEASE"

        print(f"  step {t:3d} | {phase:<8} | dist->brick: {dist_ee_brick:.3f} m"
              f" | gripper_q: {gripper_q:.3f} | ee_z: {ee_pos[2]:.3f}")

        # --- get current RGB image and query ViT policy ---
        # Must call on uw (unwrapped) — the gym TimeLimitWrapper does not expose get_obs()
        obs = uw.get_obs()
        rgb = obs["sensor_data"]["base_camera"]["rgb"][0]      # (224, 224, 3) uint8 tensor
        img = rgb.float().unsqueeze(0) / 255.0                 # (1, 224, 224, 3) float32 [0,1]
        img = img.to(device)

        with torch.no_grad():
            output = model(img)[0].cpu().numpy()               # (4,)

        action_3d = output[:3]                                 # world-frame delta
        grip_cmd  = output[3]

        # Policy outputs world-frame delta; convert to robot base frame for IK
        action_3d_base = world_to_base(action_3d)

        # --- build full 7-dim Panda action ---
        full_action        = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3] = action_3d_base
        full_action[0, 6]  = grip_cmd

        env.step(full_action)
        env.render()
        time.sleep(control_dt)

        # --- check success ---
        info = uw.evaluate()
        if info["success"].any():
            print(f"  SUCCESS at step {t}!")
            break

env.close()
