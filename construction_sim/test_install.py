import gymnasium as gym
import mani_skill.envs
import torch

print(f"ManiSkill imported successfully")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

env = gym.make(
    "PickCube-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
)

print("\nManiSkill GUI opened — built-in PickCube scene.")
print("Orbit: left-drag  |  Pan: right-drag  |  Zoom: scroll")
print("Close the viewer window, then press Enter here to continue.")

obs, _ = env.reset()
env.render()
input("\nPress Enter after closing the viewer...")
env.close()
print("Install verified. Continuing.")
