"""
Quick scene viewer — open a GUI window showing the UR10e + Panda gripper in
the pick-and-place environment.  Press Esc or close the window to exit.
"""
import sys
import os
import time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.pick_place_ur10e
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose


env = gym.make(
    "ConstructionPickPlace-UR10e-v1",
    render_mode="human",
    obs_mode="state_dict",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

obs, _ = env.reset()
uw = env.unwrapped

# Fix brick at a known pose so it's visible
_pos  = torch.tensor([[0.0, -0.35, 0.05]], dtype=torch.float32).to(uw.device)
_quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

print("Scene viewer open.  UR10e + Panda gripper at rest pose.")
print("EE world position:", uw._get_ee_pos()[0].cpu().numpy())
print("Joint positions   :", uw.agent.robot.get_qpos()[0].cpu().numpy())
print("\nPress Esc or close the window to quit.\n")

# Idle loop — hold the rest pose and render
action = np.zeros((1, 7), dtype=np.float32)
for _ in range(3000):
    env.step(action)
    env.render()
    time.sleep(1.0 / 30.0)

env.close()
