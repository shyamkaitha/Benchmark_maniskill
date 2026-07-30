"""
Diagnostic: fully instrumented closed-loop rollout. Reproduces test_policy.py's
control loop exactly (same env kwargs except render_mode=None, same brick
pinning, same image path, same world_to_base + 7-dim action assembly) and logs
every per-step quantity needed to diagnose the ee_z ~= 0.087 stall.

Read-only diagnostic - does NOT modify get_dataset.py / models.py /
train_policy.py / test_policy.py.

Note: unlike test_policy.py, this script does NOT break the loop on success -
every episode always runs the full n_steps so the tail-end (stall) behaviour
is always available for the last-60 / last-100-step analysis below. Success,
if it occurs, is recorded and reported separately.
"""

import sys
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive          # ensure primitive env is registered first
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose

import vit_env                              # registers ConstructionPickPlace-ViT-v1
from models import ViTPolicy, weights_filename

# ------------------------------------------------------------------ config
BACKBONE     = "dinov2_s14"
PRETRAINED   = True
WEIGHTS_FILE = weights_filename(BACKBONE, PRETRAINED)

BRICK_POS = np.array([0.0, -0.35, 0.05])
SEEDS     = [0, 1, 2]
N_STEPS   = 300

GRASP_HEIGHT = 0.075
STALL_HEIGHT = 0.087

TAIL_TABLE   = 60    # last-N-step table
TAIL_SUMMARY = 100   # final-N-step summary stats


def world_to_base(v):
    """World-frame delta -> robot base frame (Panda base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


def run_episode(env, uw, model, device, seed, n_steps):
    env.reset(seed=seed)

    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    ee_pos_hist     = np.zeros((n_steps + 1, 3), dtype=np.float32)
    gripper_q_hist  = np.zeros(n_steps, dtype=np.float32)
    brick_pos_hist  = np.zeros((n_steps, 3), dtype=np.float32)
    pred_hist       = np.zeros((n_steps, 4), dtype=np.float32)
    action_hist     = np.zeros((n_steps, 7), dtype=np.float32)
    success_step    = -1

    ee_pos_hist[0] = uw._get_ee_pos()[0].cpu().numpy()

    for t in range(n_steps):
        gripper_q = uw.agent.robot.get_qpos()[0, -1].cpu().item()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()

        # --- get current RGB image and query ViT policy (exactly as test_policy.py) ---
        obs = uw.get_obs()
        rgb = obs["sensor_data"]["base_camera"]["rgb"][0]      # (224, 224, 3) uint8 tensor
        img = rgb.float().unsqueeze(0) / 255.0                 # (1, 224, 224, 3) float32 [0,1]
        img = img.to(device)

        with torch.no_grad():
            output = model(img)[0].cpu().numpy()               # (4,) [dx, dy, dz, grip]

        action_3d = output[:3]                                 # world-frame delta
        grip_cmd  = 1.0 if output[3] > 0 else -1.0             # binarize: commit open/close

        action_3d_base = world_to_base(action_3d)

        full_action        = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3] = action_3d_base
        full_action[0, 6]  = grip_cmd

        env.step(full_action)

        ee_pos_hist[t + 1] = uw._get_ee_pos()[0].cpu().numpy()
        gripper_q_hist[t]  = gripper_q
        brick_pos_hist[t]  = brick_pos
        pred_hist[t]       = output
        action_hist[t]     = full_action[0]

        if success_step < 0:
            info = uw.evaluate()
            if info["success"].any():
                success_step = t

    return dict(
        ee_pos=ee_pos_hist, gripper_q=gripper_q_hist, brick_pos=brick_pos_hist,
        pred=pred_hist, action=action_hist, success_step=success_step,
    )


def report_episode(ep, seed, n_steps):
    ee_z        = ep["ee_pos"][:n_steps, 2]                       # ee_z at t (state before action t)
    achieved_dz = ep["ee_pos"][1:, 2] - ep["ee_pos"][:-1, 2]       # length n_steps
    cmd_dz      = ep["pred"][:, 2]                                 # raw model dz (world frame)
    grip_cmd    = ep["action"][:, 6]
    gripper_q   = ep["gripper_q"]

    print(f"\n{'=' * 70}\nepisode seed={seed}\n{'=' * 70}")
    if ep["success_step"] >= 0:
        print(f"  SUCCESS at step {ep['success_step']}")
    else:
        print("  did not reach success criterion within n_steps")

    print(f"\n  last {TAIL_TABLE} steps:")
    print(f"  {'t':>4} | {'ee_z':>7} | {'cmd_dz':>8} | {'achieved_dz':>11} | {'grip_cmd':>8} | {'gripper_q':>9}")
    for t in range(n_steps - TAIL_TABLE, n_steps):
        print(f"  {t:4d} | {ee_z[t]:7.4f} | {cmd_dz[t]:8.4f} | {achieved_dz[t]:11.4f} "
              f"| {grip_cmd[t]:8.1f} | {gripper_q[t]:9.4f}")

    seg_ee_z   = ee_z[-TAIL_SUMMARY:]
    seg_cmd    = cmd_dz[-TAIL_SUMMARY:]
    seg_ach    = achieved_dz[-TAIL_SUMMARY:]
    seg_grip   = grip_cmd[-TAIL_SUMMARY:]

    mean_cmd = float(seg_cmd.mean())
    mean_ach = float(seg_ach.mean())
    ratio    = mean_ach / mean_cmd if abs(mean_cmd) > 1e-6 else float("nan")

    has_neg   = (grip_cmd < 0).any()
    first_neg = int(np.argmax(grip_cmd < 0)) if has_neg else -1

    print(f"\n  summary over final {TAIL_SUMMARY} steps:")
    print(f"    ee_z             mean={seg_ee_z.mean():.4f}  std={seg_ee_z.std():.4f}")
    print(f"    cmd_dz           mean={mean_cmd:.4f}")
    print(f"    achieved_dz      mean={mean_ach:.4f}")
    print(f"    ratio achieved_dz/cmd_dz = {ratio:.4f}")
    print(f"    fraction grip_cmd < 0    = {float((seg_grip < 0).mean()):.4f}")
    if has_neg:
        print(f"    grip_cmd first went < 0 at step {first_neg}, ee_z={ee_z[first_neg]:.4f}")
    else:
        print("    grip_cmd never went < 0 in this episode")
    print(f"    gripper_q (full episode) min={gripper_q.min():.4f} "
          f"max={gripper_q.max():.4f} mean={gripper_q.mean():.4f}")


def main():
    env = gym.make(
        "ConstructionPickPlace-ViT-v1",
        render_mode=None,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        num_envs=1,
        obj_type="brick",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[-] using device: {device}")
    print(f"[-] loading model checkpoint: {WEIGHTS_FILE}  (backbone={BACKBONE}, pretrained={PRETRAINED})")

    model = ViTPolicy(backbone=BACKBONE, action_dim=4, pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_FILE, weights_only=True))
    model.to(device)
    model.eval()

    uw = env.unwrapped
    episodes = []
    for seed in SEEDS:
        ep = run_episode(env, uw, model, device, seed, N_STEPS)
        episodes.append(ep)
        report_episode(ep, seed, N_STEPS)

    env.close()

    # ------------------------------------------------------------------ save
    out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_rollout_log.npz")
    np.savez(
        out_npz,
        seeds=np.array(SEEDS),
        ee_pos=np.stack([e["ee_pos"] for e in episodes], axis=0),
        gripper_q=np.stack([e["gripper_q"] for e in episodes], axis=0),
        brick_pos=np.stack([e["brick_pos"] for e in episodes], axis=0),
        pred=np.stack([e["pred"] for e in episodes], axis=0),
        action=np.stack([e["action"] for e in episodes], axis=0),
        achieved_delta=np.stack(
            [e["ee_pos"][1:] - e["ee_pos"][:-1] for e in episodes], axis=0
        ),
        success_step=np.array([e["success_step"] for e in episodes]),
    )
    print(f"\n[-] saved results: {out_npz}")

    # ------------------------------------------------------------------ plot (episode 0)
    COL_CMD      = "#2a78d6"   # series-1 blue: commanded / predicted quantities
    COL_ACHIEVED = "#eb6834"   # series-2 orange: achieved / actual quantities
    COL_STALL    = "#d03b3b"   # status-critical red: the flagged anomaly height
    COL_GRASP    = "#52514e"   # secondary ink: neutral landmark height
    COL_BASELINE = "#898781"
    COL_GRID     = "#e1e0d9"
    COL_TEXT     = "#0b0b0b"

    ep0 = episodes[0]
    t_axis      = np.arange(N_STEPS)
    ee_z0       = ep0["ee_pos"][:N_STEPS, 2]
    cmd_dz0     = ep0["pred"][:, 2]
    achieved_dz0 = ep0["ee_pos"][1:, 2] - ep0["ee_pos"][:-1, 2]
    grip_cmd0   = ep0["action"][:, 6]
    gripper_q0  = ep0["gripper_q"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 10), sharex=True, facecolor="#fcfcfb")
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color=COL_GRID, linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COL_BASELINE)
        ax.tick_params(colors=COL_BASELINE)

    # --- subplot 1: ee_z vs t ---
    ax1.axhline(GRASP_HEIGHT, color=COL_GRASP, linestyle="--", linewidth=1.4, zorder=1)
    ax1.axhline(STALL_HEIGHT, color=COL_STALL, linestyle="--", linewidth=1.4, zorder=1)
    ax1.plot(t_axis, ee_z0, color=COL_CMD, linewidth=1.6, zorder=3)
    trans1 = ax1.get_yaxis_transform()
    ax1.text(1.0, GRASP_HEIGHT, "  grasp 0.075", transform=trans1,
              color=COL_GRASP, fontsize=9, va="bottom", ha="right")
    ax1.text(1.0, STALL_HEIGHT, "  stall 0.087", transform=trans1,
              color=COL_STALL, fontsize=9, va="top", ha="right")
    ax1.set_ylabel("ee_z (m)", color=COL_TEXT)
    ax1.set_title(f"Episode 0 (seed={SEEDS[0]}): end-effector height vs step", color=COL_TEXT, fontsize=12)

    # --- subplot 2: cmd_dz vs achieved_dz ---
    ax2.axhline(0.0, color=COL_BASELINE, linewidth=1.0, zorder=1)
    ax2.plot(t_axis, cmd_dz0, color=COL_CMD, linewidth=1.6, zorder=3, label="cmd_dz (model output)")
    ax2.plot(t_axis, achieved_dz0, color=COL_ACHIEVED, linewidth=1.6, zorder=3, label="achieved_dz (ee_z delta)")
    ax2.set_ylabel("dz (m)", color=COL_TEXT)
    ax2.set_title("Commanded vs achieved dz", color=COL_TEXT, fontsize=12)
    ax2.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=COL_TEXT)

    # --- subplot 3: grip_cmd vs gripper_q (min-max normalized onto the same axis) ---
    q_min, q_max = gripper_q0.min(), gripper_q0.max()
    q_norm = 2 * (gripper_q0 - q_min) / (q_max - q_min + 1e-8) - 1
    ax3.plot(t_axis, grip_cmd0, color=COL_CMD, linewidth=1.6, zorder=3, label="grip_cmd (commanded)")
    ax3.plot(t_axis, q_norm, color=COL_ACHIEVED, linewidth=1.6, zorder=3,
             label=f"gripper_q (actual, normalized [{q_min:.3f}, {q_max:.3f}] -> [-1,1])")
    ax3.set_xlabel("step t", color=COL_TEXT)
    ax3.set_ylabel("grip_cmd  /  gripper_q (normalized)", color=COL_TEXT)
    ax3.set_title("Commanded gripper vs actual joint position", color=COL_TEXT, fontsize=12)
    ax3.legend(frameon=False, loc="lower left", fontsize=8, labelcolor=COL_TEXT)

    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_rollout_log.png")
    fig.savefig(out_png, dpi=150)
    print(f"[-] saved plot: {out_png}")


if __name__ == "__main__":
    main()
