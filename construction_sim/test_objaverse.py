"""
Opens the Objaverse construction scene. No prompts.

Usage:
    python construction_sim/test_objaverse.py           # defaults to brick
    python construction_sim/test_objaverse.py pipe
"""
import sys
sys.path.insert(0, "construction_sim")
import envs.construction_objaverse
import gymnasium as gym

obj_type = sys.argv[1] if len(sys.argv) > 1 else "brick"

print(f"\nObjaverse scene — object: {obj_type}")
print("left-drag: orbit  |  right-drag: pan  |  scroll: zoom")
print("Close the viewer window when done.\n")

env = gym.make(
    "ConstructionPickPlace-Objaverse-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
    obj_type=obj_type,
)
obs, _ = env.reset(seed=42)
viewer = env.render()
viewer.set_camera_xyz(-1.0, -1.3, 0.9)
viewer.set_camera_rpy(0, -0.4, 0.7)
viewer.paused = True
print("Viewer running — close the window to exit.\n")
while not viewer.closed:
    env.render()
env.close()
print("Done.")
