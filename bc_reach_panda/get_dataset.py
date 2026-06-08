import sys
import os
import numpy as np
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive
import gymnasium as gym


# parameters
n_demos          = 200
n_steps          = 200
action_magnitude = 0.1
reach_threshold  = 0.05

# create the ManiSkill3 environment — Panda robot, brick object
env = gym.make(
    "ConstructionPickPlace-Primitive-v1",
    render_mode=None,
    obs_mode="state_dict",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

# collect demonstrations
dataset = []
for demo_idx in range(n_demos):

    env.reset()
    uw = env.unwrapped

    for t in range(n_steps):

        # get positions — squeeze the batch dim (1, 3) -> (3,)
        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()

        # proportional reach: speed ramps down as EE closes in, preventing overshoot jitter
        action_3d = brick_pos - ee_pos
        norm = np.linalg.norm(action_3d)
        speed = min(action_magnitude, norm * 0.5)
        if norm > 1e-6:
            action_3d = action_3d / norm * speed
        else:
            action_3d = np.zeros(3)

        # store state-action pair
        state = ee_pos.tolist() + brick_pos.tolist()
        dataset.append(state + action_3d.tolist())

        # build full 7-dim action (Panda pd_ee_delta_pose: 6 arm + 1 gripper)
        full_action = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3] = action_3d

        env.step(full_action)

        # stop early if the end-effector has reached the brick
        if norm < reach_threshold:
            break

    print(f"demo {demo_idx + 1}/{n_demos} | total pairs: {len(dataset)}")

env.close()

pickle.dump(dataset, open("dataset.pkl", "wb"))
print("dataset has this many state-action pairs:", len(dataset))
