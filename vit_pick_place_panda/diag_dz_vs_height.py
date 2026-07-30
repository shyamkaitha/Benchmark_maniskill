"""
Diagnostic: sweep the end-effector height above the brick (through and beyond
the trained descent trajectory) and record the trained ViT policy's predicted
world-frame dz at each height, to see whether predictions collapse / flip
sign off-manifold near the observed stall height (ee_z ~= 0.087).

Read-only diagnostic - does NOT modify get_dataset.py / models.py /
train_policy.py / test_policy.py. Env setup, brick pinning, the scripted
controller (proportional_delta / world_to_base), and model loading are
copied verbatim from those files.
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

BRICK_POS         = np.array([0.0, -0.35, 0.05])
action_magnitude  = 0.08
PREGRASP_THRESH   = 0.03
CONVERGE_THRESH   = 0.008
MAX_STEPS         = 300

GRASP_HEIGHT = 0.075
STALL_HEIGHT = 0.087

Z_TARGETS = np.arange(0.055, 0.185, 0.005)


def proportional_delta(target, current, mag):
    diff  = target - current
    norm  = np.linalg.norm(diff)
    speed = min(mag, norm)
    if norm < 1e-6:
        return np.zeros(3), 0.0
    return diff / norm * speed, norm


def world_to_base(v):
    """World-frame delta -> robot base frame (Panda base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


def drive_to_height(env, uw, z_target):
    pregrasp_pos = np.array([BRICK_POS[0], BRICK_POS[1], 0.15])
    target       = np.array([BRICK_POS[0], BRICK_POS[1], z_target])

    phase     = "PREGRASP"
    converged = False
    ee_pos    = uw._get_ee_pos()[0].cpu().numpy()

    for _ in range(MAX_STEPS):
        ee_pos = uw._get_ee_pos()[0].cpu().numpy()

        if phase == "PREGRASP":
            delta_world, dist = proportional_delta(pregrasp_pos, ee_pos, action_magnitude)
            if dist < PREGRASP_THRESH:
                phase = "DESCEND"
        else:  # DESCEND (straight to z_target; may be up or down from pregrasp)
            delta_world, dist = proportional_delta(target, ee_pos, action_magnitude)
            if dist < CONVERGE_THRESH:
                converged = True
                break

        gripper_cmd         = 1.0
        action_3d            = world_to_base(delta_world)
        full_action           = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3]    = action_3d
        full_action[0, 6]     = gripper_cmd
        env.step(full_action)

    return ee_pos, converged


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

    achieved_z  = []
    preds       = []
    converged_l = []

    print(f"\n{'z_target':>9} | {'achieved_z':>10} | {'pred dx':>8} | {'pred dy':>8} "
          f"| {'pred dz':>8} | {'pred grip':>9} | converged?")
    print("-" * 84)

    for z_target in Z_TARGETS:
        env.reset(seed=0)
        uw = env.unwrapped

        _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
        _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
        uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

        ee_pos, converged = drive_to_height(env, uw, z_target)

        # --- capture image + query the model exactly as test_policy.py does ---
        obs = uw.get_obs()
        rgb = obs["sensor_data"]["base_camera"]["rgb"][0]      # (224, 224, 3) uint8 tensor
        img = rgb.float().unsqueeze(0) / 255.0                 # (1, 224, 224, 3) float32 [0,1]
        img = img.to(device)

        with torch.no_grad():
            output = model(img)[0].cpu().numpy()                # (4,) [dx, dy, dz, grip]

        achieved_z.append(ee_pos[2])
        preds.append(output)
        converged_l.append(converged)

        print(f"{z_target:9.3f} | {ee_pos[2]:10.4f} | {output[0]:8.4f} | {output[1]:8.4f} "
              f"| {output[2]:8.4f} | {output[3]:9.4f} | {converged}")

    env.close()

    achieved_z  = np.array(achieved_z)
    preds       = np.stack(preds, axis=0)          # (N, 4)
    converged_a = np.array(converged_l)

    out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_dz_vs_height.npz")
    np.savez(out_npz, achieved_z=achieved_z, preds=preds, converged=converged_a, z_targets=Z_TARGETS)
    print(f"\n[-] saved results: {out_npz}")

    # ------------------------------------------------------------------ plot
    # Palette: validated categorical slots (blue=series-1, red=critical-status)
    # from the dataviz skill's reference palette; light chart surface.
    COL_DZ       = "#2a78d6"   # series-1 blue
    COL_GRIP     = "#eb6834"   # series-2 orange
    COL_STALL    = "#d03b3b"   # status-critical red (the flagged anomaly)
    COL_GRASP    = "#52514e"   # secondary ink (neutral landmark)
    COL_BASELINE = "#898781"   # muted axis/zero-line
    COL_GRID     = "#e1e0d9"
    COL_TEXT     = "#0b0b0b"
    COL_FAIL     = "#d03b3b"

    order = np.argsort(achieved_z)
    z_sorted    = achieved_z[order]
    dz_sorted   = preds[order, 2]
    grip_sorted = preds[order, 3]
    conv_sorted = converged_a[order]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, facecolor="#fcfcfb")

    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color=COL_GRID, linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COL_BASELINE)
        ax.tick_params(colors=COL_BASELINE)

    # --- subplot 1: predicted dz vs achieved ee_z ---
    ax1.axhline(0.0, color=COL_BASELINE, linewidth=1.2, zorder=1)
    ax1.axvline(GRASP_HEIGHT, color=COL_GRASP, linestyle="--", linewidth=1.4, zorder=1)
    ax1.axvline(STALL_HEIGHT, color=COL_STALL, linestyle="--", linewidth=1.4, zorder=1)
    ax1.plot(z_sorted, dz_sorted, color=COL_DZ, linewidth=2.0, zorder=3)
    ok = conv_sorted
    ax1.scatter(z_sorted[ok], dz_sorted[ok], color=COL_DZ, marker="o", s=36,
                edgecolor="#fcfcfb", linewidth=0.8, zorder=4, label="converged")
    ax1.scatter(z_sorted[~ok], dz_sorted[~ok], color=COL_FAIL, marker="x", s=48,
                linewidth=2.0, zorder=4, label="did not converge")

    # x in data coords, y in axes-fraction coords: keeps labels pinned near the
    # top of the plot regardless of the data's y-range, and staggered so the
    # two closely-spaced reference lines (0.075 / 0.087) don't collide.
    trans1 = ax1.get_xaxis_transform()
    ax1.text(GRASP_HEIGHT, 0.97, "grasp height 0.075", transform=trans1,
              color=COL_GRASP, fontsize=9, va="top", ha="left")
    ax1.text(STALL_HEIGHT, 0.88, "observed stall 0.087", transform=trans1,
              color=COL_STALL, fontsize=9, va="top", ha="left")
    ax1.set_ylabel("predicted dz (world frame)", color=COL_TEXT)
    ax1.set_title("Predicted dz vs achieved end-effector height", color=COL_TEXT, fontsize=12)
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.78),
               fontsize=9, labelcolor=COL_TEXT)

    # --- subplot 2: predicted grip vs achieved ee_z ---
    ax2.axhline(0.0, color=COL_BASELINE, linewidth=1.2, zorder=1)
    ax2.axvline(GRASP_HEIGHT, color=COL_GRASP, linestyle="--", linewidth=1.4, zorder=1)
    ax2.axvline(STALL_HEIGHT, color=COL_STALL, linestyle="--", linewidth=1.4, zorder=1)
    trans2 = ax2.get_xaxis_transform()
    ax2.text(GRASP_HEIGHT, 0.95, "grasp height 0.075", transform=trans2,
              color=COL_GRASP, fontsize=9, va="top", ha="left")
    ax2.text(STALL_HEIGHT, 0.86, "observed stall 0.087", transform=trans2,
              color=COL_STALL, fontsize=9, va="top", ha="left")
    ax2.plot(z_sorted, grip_sorted, color=COL_GRIP, linewidth=2.0, zorder=3)
    ax2.scatter(z_sorted, grip_sorted, color=COL_GRIP, marker="o", s=30,
                edgecolor="#fcfcfb", linewidth=0.8, zorder=4)

    ax2.set_xlabel("achieved end-effector z (m)", color=COL_TEXT)
    ax2.set_ylabel("predicted grip", color=COL_TEXT)
    ax2.set_title("Predicted grip vs achieved end-effector height", color=COL_TEXT, fontsize=12)

    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_dz_vs_height.png")
    fig.savefig(out_png, dpi=150)
    print(f"[-] saved plot: {out_png}")

    # ------------------------------------------------------------------ interpretation
    print("\n=== interpretation ===")
    print("Under the covariate-shift hypothesis, dz should be strongly negative at heights")
    print("the demos actually covered during descent, then collapse toward zero (or flip")
    print("sign) in a narrow band around the observed stall height / outside the trained")
    print("descent path, since those states were rarely or never seen during training.")

    band_mask = (achieved_z >= 0.075) & (achieved_z <= 0.12)
    if band_mask.any():
        band_z  = achieved_z[band_mask]
        band_dz = preds[band_mask, 2]
        min_idx = np.argmin(np.abs(band_dz))
        print(f"\nMinimum |predicted dz| in the 0.075-0.12 m band occurs at achieved ee_z = "
              f"{band_z[min_idx]:.4f}  (predicted dz = {band_dz[min_idx]:+.4f})")
    else:
        print("\nNo swept points landed in the 0.075-0.12 m band (check convergence above).")


if __name__ == "__main__":
    main()
