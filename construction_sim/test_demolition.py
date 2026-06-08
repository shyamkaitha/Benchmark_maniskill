"""
Opens the Demolition scene (PandaStick knocks down a 3x3 brick wall).

Usage:
    python construction_sim/test_demolition.py
"""
import sys
sys.path.insert(0, "construction_sim")
import envs.demolition
import gymnasium as gym

print("\nDemolition scene — PandaStick vs 3×3 brick wall")
print("left-drag: orbit  |  right-drag: pan  |  scroll: zoom")
print("Close the viewer window when done.\n")

env = gym.make(
    "Demolition-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
)
obs, _ = env.reset(seed=42)
viewer = env.render()
viewer.set_camera_xyz(-1.2, -0.4, 1.2)
viewer.set_camera_rpy(0, -0.4, 0.9)
viewer.paused = True
print("Viewer running — close the window to exit.\n")
while not viewer.closed:
    env.render()
env.close()
print("Done.")