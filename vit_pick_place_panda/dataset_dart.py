import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive          # ensure primitive env is registered first
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose

import vit_env                              # registers ConstructionPickPlace-ViT-v1


# ------------------------------------------------------------------ parameters
# Identical collection loop to get_dataset.py, plus DART noise injection on
# the EXECUTED action (the STORED label stays the clean expert action - see
# the DART noise block inside the step loop below).
n_demos          = 80
n_steps          = 500
action_magnitude = 0.08
RENDER           = False

# ---- DART noise ----
DART_SIGMA        = 0.01   # per-axis std, meters
DART_CLIP         = 0.08   # per-axis clip on the executed delta
MIN_SUCCESS_DEMOS = 70     # sanity floor: sigma=0.01 must not break the expert

# ---- sanity-check proxy ----
# uw.evaluate()'s bin-success requires the brick's center within a z-band of
# [-0.075, +0.075] around BIN_CENTER for 5 consecutive steps; investigation
# (see session notes) confirmed the scripted CARRY->RELEASE hand-off drops the
# brick at a resting height ~0.09 - just outside that band - INDEPENDENT of
# DART noise (the original noise-free dataset.npz also has 0/80 env-success).
# So the DART sanity gate uses a grasp-lift proxy instead: did the arm ever
# actually get the brick off the ground. Brick height alone (no gripper_q
# condition) is used because a closed-around-the-brick gripper_q sits above
# the closed-on-air value, so gating on both could reject good grasps.
LIFT_PROXY_HEIGHT = 0.15   # brick_pos[2] >= this at any step => "picked up"

# ---- RELEASE-tail cap ----
# Once RELEASE begins the commanded delta is always zero (the arm holds
# still); the only thing left to happen is the dropped brick settling under
# gravity. Once that settles, nothing further changes for the rest of the
# 500-step budget (confirmed: original demos sit frozen for a 77-step
# identical tail). End the demo once the brick has stopped moving for
# RELEASE_SETTLE_STEPS steps, instead of padding out to n_steps.
RELEASE_SETTLE_STEPS = 15
RELEASE_SETTLE_EPS   = 1e-4   # brick per-step displacement below this = "static"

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

# Phases during which the executed action gets DART noise injected. GRASP and
# RELEASE stay clean so the grasp/release moment itself is never perturbed.
NOISY_PHASES = {"PREGRASP", "DESCEND", "LIFT", "CARRY"}


def proportional_delta(target, current, mag):
    diff  = target - current
    norm  = np.linalg.norm(diff)
    speed = min(mag, norm)
    if norm < 1e-6:
        return np.zeros(3), 0.0
    return diff / norm * speed, norm


def world_to_base(v):
    """World-frame delta → robot base frame (Panda base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


# ------------------------------------------------------------------ environment
# obs_mode="rgb" → env.get_obs() returns sensor_data with 224x224 RGB images
env = gym.make(
    "ConstructionPickPlace-ViT-v1",
    render_mode="human" if RENDER else None,
    obs_mode="rgb",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

# ------------------------------------------------------------------ collect demos
all_images      = []   # each entry: (224, 224, 3) uint8 numpy array
all_actions     = []   # each entry: (4,)           float32 numpy array  [dx, dy, dz, grip]  (CLEAN label)
all_episode_ids = []   # each entry: int             demo_idx this frame belongs to

n_proxy_success = 0     # gate: brick was ever lifted off the ground
n_env_success   = 0     # informational only: uw.evaluate()'s strict bin-success
failed_demos    = []
gripper_q_at_lift_all = []

for demo_idx in range(n_demos):

    env.reset()
    uw = env.unwrapped

    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    pregrasp_pos = BRICK_POS + np.array([0.0, 0.0, 0.15])
    grasp_pos    = BRICK_POS.copy()

    phase             = "PREGRASP"
    grasp_count       = 0
    proxy_lifted      = False
    proxy_lift_step   = None
    gripper_q_at_lift = None
    env_success       = False
    release_static_count = 0
    prev_release_brick_pos = None
    end_reason        = "max_steps"

    for t in range(n_steps):

        # --- capture RGB image of the CURRENT physics state ---
        obs = uw.get_obs()
        rgb = obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()
        # rgb shape: (224, 224, 3), dtype: uint8, values: [0, 255]

        # --- read state for scripted controller ---
        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()
        gripper_q = uw.agent.robot.get_qpos()[0, -1].cpu().item()

        # --- 6-phase scripted policy (identical to get_dataset.py) ---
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

        # --- grasp-lift proxy: brick ever off the ground (see LIFT_PROXY_HEIGHT above) ---
        if not proxy_lifted and brick_pos[2] >= LIFT_PROXY_HEIGHT:
            proxy_lifted      = True
            proxy_lift_step   = t
            gripper_q_at_lift = gripper_q
            print(f"  >>> demo {demo_idx + 1}: grasp-lift proxy hit at step {t} "
                  f"(brick_z={brick_pos[2]:.3f}, gripper_q={gripper_q:.4f})")

        print(f"  step {t:3d} | {phase:<10} | ee_z={ee_pos[2]:.3f} | gripper_q={gripper_q:.3f}")

        # --- store (image, CLEAN action) pair - unchanged from get_dataset.py ---
        all_images.append(rgb)
        all_actions.append(np.array(delta_world.tolist() + [gripper_cmd], dtype=np.float32))
        all_episode_ids.append(demo_idx)

        # --- DART: execute a noised version of delta_world (label above stays clean) ---
        if phase in NOISY_PHASES:
            eps = np.random.normal(0.0, DART_SIGMA, size=3)
            exec_delta = np.clip(delta_world + eps, -DART_CLIP, DART_CLIP)
        else:
            exec_delta = delta_world   # GRASP / RELEASE stay clean

        # --- execute action ---
        action_3d          = world_to_base(exec_delta)
        full_action        = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3] = action_3d
        full_action[0, 6]  = gripper_cmd

        env.step(full_action)
        if RENDER:
            env.render()

        info = uw.evaluate()
        if info["success"].any() and not env_success:
            env_success = True
            print(f"  demo {demo_idx + 1}: ENV SUCCESS (strict bin-check) at step {t}!")
            end_reason = "env_success"
            break

        # --- RELEASE-tail cap: end the demo once the dropped brick has
        #     settled, instead of padding out the remaining budget ---
        if phase == "RELEASE":
            if prev_release_brick_pos is not None:
                disp = np.linalg.norm(brick_pos - prev_release_brick_pos)
                release_static_count = release_static_count + 1 if disp < RELEASE_SETTLE_EPS else 0
            prev_release_brick_pos = brick_pos.copy()
            if release_static_count >= RELEASE_SETTLE_STEPS:
                end_reason = "release_settled"
                break
        else:
            release_static_count   = 0
            prev_release_brick_pos = None

    if proxy_lifted:
        n_proxy_success += 1
        gripper_q_at_lift_all.append(gripper_q_at_lift)
    else:
        failed_demos.append(demo_idx + 1)
    if env_success:
        n_env_success += 1

    print(f"demo {demo_idx + 1}/{n_demos} | phase={phase} | end_reason={end_reason} "
          f"| proxy_lifted={proxy_lifted} (step={proxy_lift_step}) | env_success={env_success} "
          f"| pairs so far: {len(all_images)}")

env.close()

# ------------------------------------------------------------------ sanity check
print(f"\n{n_proxy_success}/{n_demos} demos hit the grasp-lift proxy "
      f"(brick_z >= {LIFT_PROXY_HEIGHT}m) under DART noise (sigma={DART_SIGMA})  <- GATE")
print(f"{n_env_success}/{n_demos} demos hit the strict env bin-success  <- informational only; "
      f"investigation found this is ~0 even for the noise-free baseline (see session notes: "
      f"the scripted CARRY->RELEASE hand-off drops the brick at a resting height ~0.09m, just "
      f"outside the success z-band of [-0.075, 0.075])")
if gripper_q_at_lift_all:
    gq = np.array(gripper_q_at_lift_all)
    print(f"gripper_q at the moment of lift: mean={gq.mean():.4f}  min={gq.min():.4f}  "
          f"max={gq.max():.4f}  (informational - not gated on)")
if failed_demos:
    print(f"  demos that never hit the grasp-lift proxy: {failed_demos}")

if n_proxy_success < MIN_SUCCESS_DEMOS:
    raise RuntimeError(
        f"DART collection sanity check FAILED: only {n_proxy_success}/{n_demos} demos "
        f"hit the grasp-lift proxy (need >= {MIN_SUCCESS_DEMOS}). sigma={DART_SIGMA} likely "
        f"too large for the scripted expert to recover from - reduce DART_SIGMA or inspect the "
        f"failed-demo phases above. Aborting WITHOUT saving dataset_dart.npz."
    )

# ------------------------------------------------------------------ save dataset
images_arr      = np.stack(all_images, axis=0)                        # (N, 224, 224, 3) uint8
actions_arr     = np.stack(all_actions, axis=0)                       # (N, 4) float32
episode_ids_arr = np.array(all_episode_ids, dtype=np.int32)           # (N,) int32

np.savez_compressed(
    "dataset_dart.npz",
    images=images_arr, actions=actions_arr, episode_ids=episode_ids_arr,
)
print(f"\ndataset saved: {len(all_images)} image-action pairs")
print(f"  images     : {images_arr.shape}  dtype={images_arr.dtype}")
print(f"  actions    : {actions_arr.shape}  dtype={actions_arr.dtype}")
print(f"  episode_ids: {episode_ids_arr.shape}  dtype={episode_ids_arr.dtype}")
