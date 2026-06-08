import sys
import os
import time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.material_handling
import gymnasium as gym

from models import MLPPolicy


# parameters
n_tests    = 10
n_steps    = 200
control_dt = 1.0 / 30.0   # slow down so the viewer is watchable

# create the ManiSkill3 environment — render_mode="human" opens the SAPIEN GUI
env = gym.make(
    "MaterialHandling-v1",
    render_mode="human",
    obs_mode="state_dict",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
)

# load the trained model
model = MLPPolicy(state_dim=6, hidden_dim=64, action_dim=3)
model.load_state_dict(torch.load("model_weights", weights_only=True))
model.eval()

# run test episodes
for test_idx in range(n_tests):

    env.reset()
    uw = env.unwrapped
    print(f"\n--- episode {test_idx + 1}/{n_tests} ---")

    for t in range(n_steps):

        # get positions — squeeze the batch dim (1, 3) -> (3,)
        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()

        dist = np.linalg.norm(brick_pos - ee_pos)
        print(f"  step {t:3d} | dist ee->brick: {dist:.4f} m")

        # build state and get 3D action from the learned policy
        state      = torch.FloatTensor(ee_pos.tolist() + brick_pos.tolist())
        action_3d  = model(state).detach().numpy()

        # pad to 12-dim action
        full_action = np.zeros((1, 12), dtype=np.float32)
        full_action[0, :3] = action_3d

        env.step(full_action)
        env.render()          # update the SAPIEN viewer each step
        time.sleep(control_dt)

        if dist < 0.05:
            print(f"  reached brick at step {t}!")
            break

env.close()
