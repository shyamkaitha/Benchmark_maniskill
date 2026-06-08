"""
Opens the Material Handling scene (Fetch picks and delivers a brick).

Usage:
    python construction_sim/test_material_handling.py
"""
import sys
sys.path.insert(0, "construction_sim")
import envs.material_handling
import gymnasium as gym

print("\nMaterial Handling scene — Fetch mobile manipulator")
print("left-drag: orbit  |  right-drag: pan  |  scroll: zoom")
print("Close the viewer window when done.\n")

env = gym.make(
    "MaterialHandling-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
)
obs, _ = env.reset(seed=42)
viewer = env.render()
viewer.set_camera_xyz(2.2, 0.5, 1.6)
viewer.set_camera_rpy(0, -0.4, -1.2)
viewer.paused = True
print("Viewer running — close the window to exit.\n")
while not viewer.closed:
    env.render()
env.close()
print("Done.")