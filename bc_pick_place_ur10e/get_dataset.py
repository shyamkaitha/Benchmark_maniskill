import sys
import os
import numpy as np
import pickle
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.pick_place_ur10e          # registers UR10ePanda agent + ConstructionPickPlace-UR10e-v1
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose


# ------------------------------------------------------------------ parameters
n_demos          = 80
n_steps          = 500
action_magnitude = 0.08     # max EE delta per step (m)
RENDER           = False    # set True to watch collection (slower)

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
    """World-frame delta → robot base frame (base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


# ------------------------------------------------------------------ environment
env = gym.make(
    "ConstructionPickPlace-UR10e-v1",
    render_mode="human" if RENDER else None,
    obs_mode="state_dict",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

# ------------------------------------------------------------------ collect demos
dataset = []

for demo_idx in range(n_demos):

    env.reset()
    uw = env.unwrapped

    # Fixed brick pose so every demo starts identically
    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    pregrasp_pos = BRICK_POS + np.array([0.0, 0.0, 0.15])
    grasp_pos    = BRICK_POS.copy()

    phase       = "PREGRASP"
    grasp_count = 0

    for t in range(n_steps):

        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()
        gripper_q = uw.agent.robot.get_qpos()[0, -1].cpu().item()

        state = ee_pos.tolist() + brick_pos.tolist() + BIN_CENTER.tolist() + [gripper_q]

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

        dataset.append(state + delta_world.tolist() + [gripper_cmd])

        action_3d = world_to_base(delta_world)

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

    print(f"demo {demo_idx + 1}/{n_demos} | phase={phase} | pairs so far: {len(dataset)}")

env.close()

pickle.dump(dataset, open("dataset.pkl", "wb"))
print(f"\ndataset saved: {len(dataset)} state-action pairs")
