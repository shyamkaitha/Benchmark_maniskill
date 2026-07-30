"""
Diagnostic: at each swept height, probe the trained policy's predicted dz with
the gripper OPEN (replicates diag_dz_vs_height.py) vs freshly CLOSED on air,
to test whether a closed-gripper image flips the policy into a different
(e.g. LIFT-like) prediction mode near the observed stall height.

Read-only diagnostic - does NOT modify get_dataset.py / models.py /
train_policy.py / test_policy.py / diag_dz_vs_height.py. Reuses
diag_dz_vs_height.py's scripted-drive helper (drive_to_height) and sweep
constants directly via import, rather than duplicating them.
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
from models import ViTPolicy

from diag_dz_vs_height import (
    BACKBONE, PRETRAINED, WEIGHTS_FILE, BRICK_POS,
    GRASP_HEIGHT, STALL_HEIGHT, Z_TARGETS, drive_to_height,
)

CLOSE_STEPS = 15   # steps to hold gripper_cmd=-1.0 in place before the CLOSED probe


def reset_and_drive(env, uw, z_target):
    """One fresh reset + brick pin + scripted drive (gripper open) to z_target."""
    env.reset(seed=0)
    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))
    return drive_to_height(env, uw, z_target)


def infer(uw, model, device):
    # exactly as test_policy.py's image path
    obs = uw.get_obs()
    rgb = obs["sensor_data"]["base_camera"]["rgb"][0]
    img = rgb.float().unsqueeze(0) / 255.0
    img = img.to(device)
    with torch.no_grad():
        return model(img)[0].cpu().numpy()


def main():
    env = gym.make(
        "ConstructionPickPlace-ViT-v1",
        render_mode=None,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        num_envs=1,
        obj_type="brick",
    )
    uw = env.unwrapped

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[-] using device: {device}")
    print(f"[-] loading model checkpoint: {WEIGHTS_FILE}  (backbone={BACKBONE}, pretrained={PRETRAINED})")

    model = ViTPolicy(backbone=BACKBONE, action_dim=4, pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_FILE, weights_only=True))
    model.to(device)
    model.eval()

    achieved_z_l = []
    open_preds   = []
    closed_preds = []
    open_conv_l  = []
    closed_conv_l = []

    print(f"\n{'z_target':>9} | {'achieved_z':>10} | {'dz_open':>8} | {'grip_open':>9} "
          f"| {'dz_closed':>9} | {'grip_closed':>11}")
    print("-" * 78)

    for z_target in Z_TARGETS:
        # --- (a) OPEN probe: fresh reset + drive, gripper open, capture + infer ---
        ee_pos_o, conv_o = reset_and_drive(env, uw, z_target)
        out_open = infer(uw, model, device)

        # --- (b) CLOSED probe: separate fresh reset + drive to the SAME target,
        #         then hold position with gripper_cmd=-1.0 for CLOSE_STEPS ---
        ee_pos_c, conv_c = reset_and_drive(env, uw, z_target)
        full_action = np.zeros((1, 7), dtype=np.float32)
        full_action[0, 6] = -1.0   # zero translation, gripper closing
        for _ in range(CLOSE_STEPS):
            env.step(full_action)
        out_closed = infer(uw, model, device)

        achieved_z_l.append(ee_pos_o[2])
        open_preds.append(out_open)
        closed_preds.append(out_closed)
        open_conv_l.append(conv_o)
        closed_conv_l.append(conv_c)

        print(f"{z_target:9.3f} | {ee_pos_o[2]:10.4f} | {out_open[2]:8.4f} | {out_open[3]:9.4f} "
              f"| {out_closed[2]:9.4f} | {out_closed[3]:11.4f}")

    env.close()

    achieved_z   = np.array(achieved_z_l)
    open_preds   = np.stack(open_preds, axis=0)
    closed_preds = np.stack(closed_preds, axis=0)
    open_conv    = np.array(open_conv_l)
    closed_conv  = np.array(closed_conv_l)

    out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_dz_vs_height_gripper.npz")
    np.savez(
        out_npz, achieved_z=achieved_z, open_preds=open_preds, closed_preds=closed_preds,
        open_converged=open_conv, closed_converged=closed_conv, z_targets=Z_TARGETS,
    )
    print(f"\n[-] saved results: {out_npz}")

    # ------------------------------------------------------------------ plot
    COL_OPEN     = "#2a78d6"   # series-1 blue
    COL_CLOSED   = "#eb6834"   # series-2 orange
    COL_STALL    = "#d03b3b"   # status-critical red
    COL_GRASP    = "#52514e"
    COL_BASELINE = "#898781"
    COL_GRID     = "#e1e0d9"
    COL_TEXT     = "#0b0b0b"

    order = np.argsort(achieved_z)
    z_sorted         = achieved_z[order]
    dz_open_sorted   = open_preds[order, 2]
    dz_closed_sorted = closed_preds[order, 2]

    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=COL_GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COL_BASELINE)
    ax.tick_params(colors=COL_BASELINE)

    ax.axhline(0.0, color=COL_BASELINE, linewidth=1.2, zorder=1)
    ax.axvline(GRASP_HEIGHT, color=COL_GRASP, linestyle="--", linewidth=1.4, zorder=1)
    ax.axvline(STALL_HEIGHT, color=COL_STALL, linestyle="--", linewidth=1.4, zorder=1)

    trans = ax.get_xaxis_transform()
    ax.text(GRASP_HEIGHT, 0.97, "grasp height 0.075", transform=trans,
            color=COL_GRASP, fontsize=9, va="top", ha="left")
    ax.text(STALL_HEIGHT, 0.88, "observed stall 0.087", transform=trans,
            color=COL_STALL, fontsize=9, va="top", ha="left")

    ax.plot(z_sorted, dz_open_sorted, color=COL_OPEN, marker="o", markersize=5,
            linewidth=2.0, zorder=3, label="dz, gripper OPEN")
    ax.plot(z_sorted, dz_closed_sorted, color=COL_CLOSED, marker="o", markersize=5,
            linewidth=2.0, zorder=3, label="dz, gripper CLOSED")

    ax.set_xlabel("achieved end-effector z (m)", color=COL_TEXT)
    ax.set_ylabel("predicted dz (world frame)", color=COL_TEXT)
    ax.set_title("Predicted dz vs height: gripper OPEN vs CLOSED", color=COL_TEXT, fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=COL_TEXT)

    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_dz_vs_height_gripper.png")
    fig.savefig(out_png, dpi=150)
    print(f"[-] saved plot: {out_png}")

    # ------------------------------------------------------------------ interpretation
    print("\n=== interpretation ===")
    band_mask = (achieved_z >= 0.08) & (achieved_z <= 0.10)
    if band_mask.any():
        band_open   = open_preds[band_mask, 2]
        band_closed = closed_preds[band_mask, 2]
        print(f"  0.08-0.10 m band: mean dz_open={band_open.mean():+.4f}  "
              f"mean dz_closed={band_closed.mean():+.4f}")
        if band_open.mean() < -0.02 and band_closed.mean() > -0.01:
            print("  dz_closed is near-zero/positive while dz_open is strongly negative in this band:")
            print("  the closed-gripper image appears to flip the policy into its LIFT-like mode -")
            print("  supports the early-grip-flip / mode-boundary hypothesis.")
        else:
            print("  dz_open and dz_closed do not show the sharp divergence predicted by the")
            print("  mode-boundary hypothesis in this band - the stall is more likely driven by")
            print("  timing/command-execution effects (see diag_rollout_log.py, script 3).")
    else:
        print("  no swept points landed in the 0.08-0.10 m band.")

    print("\n  Cross-reference with diag_rollout_log.py (script 3):")
    print("  - grip_cmd first going negative at ee_z > 0.08 (before grasp height) -> gripper is the trigger.")
    print("  - cmd_dz staying around -0.05 while achieved_dz ~ 0 -> command-execution gap, not a policy issue.")
    print("  - cmd_dz itself shrinking toward -0.01..0 as ee_z settles near 0.083-0.087 (gripper open) ->")
    print("    limit-cycle-around-the-trough picture.")


if __name__ == "__main__":
    main()
