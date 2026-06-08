import sys
import os
import numpy as np
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.material_handling
import gymnasium as gym


# parameters
n_demos          = 200
n_steps          = 300
action_magnitude = 0.1
reach_threshold  = 0.05

# create the ManiSkill3 environment
env = gym.make(
    "MaterialHandling-v1",
    render_mode=None,
    obs_mode="state_dict",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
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

        # expert action: direction from ee to brick, clipped to max magnitude
        action_3d = brick_pos - ee_pos
        norm = np.linalg.norm(action_3d)
        if norm > action_magnitude:
            action_3d *= action_magnitude / norm

        # store state-action pair
        state = ee_pos.tolist() + brick_pos.tolist()
        dataset.append(state + action_3d.tolist())

        # build full 12-dim action (only first 3 are EE delta position)
        full_action = np.zeros((1, 12), dtype=np.float32)
        full_action[0, :3] = action_3d

        env.step(full_action)

        # stop early if the end-effector has reached the brick
        if norm < reach_threshold:
            break

    print(f"demo {demo_idx + 1}/{n_demos} | total pairs: {len(dataset)}")

env.close()

pickle.dump(dataset, open("dataset.pkl", "wb"))
print("dataset has this many state-action pairs:", len(dataset))
