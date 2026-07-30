"""
Diagnostic: prove the image get_dataset.py stores and the image test_policy.py
feeds the model are bit-identical at the same physical state.

Read-only diagnostic - does NOT modify get_dataset.py / models.py /
train_policy.py / test_policy.py. Env setup, brick pinning, and the two
capture styles are copied verbatim from those files.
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

BRICK_POS = np.array([0.0, -0.35, 0.05])


def capture_dataset_style(uw):
    # exactly as get_dataset.py: obs["sensor_data"][...]["rgb"][0].cpu().numpy()
    obs = uw.get_obs()
    return obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()


def capture_test_style(uw):
    # exactly as test_policy.py's tensor path, converted to uint8 numpy for comparison
    obs = uw.get_obs()
    rgb = obs["sensor_data"]["base_camera"]["rgb"][0]      # (224, 224, 3) uint8 tensor
    return rgb.cpu().numpy()


def compare(rgb_a, rgb_b, label, name_a="A", name_b="B"):
    print(f"\n--- {label} ---")
    print(f"  {name_a:<10}: shape={rgb_a.shape} dtype={rgb_a.dtype}")
    print(f"  {name_b:<10}: shape={rgb_b.shape} dtype={rgb_b.dtype}")

    equal = np.array_equal(rgb_a, rgb_b)
    diff = np.abs(rgb_a.astype(np.int32) - rgb_b.astype(np.int32))
    max_diff = int(diff.max())
    n_diff_pixels = int((diff.max(axis=-1) > 0).sum())

    print(f"  array_equal        : {equal}")
    print(f"  max abs pixel diff : {max_diff}")
    print(f"  differing pixels   : {n_diff_pixels} / {rgb_a.shape[0] * rgb_a.shape[1]}")
    return equal, max_diff, n_diff_pixels


def main():
    env = gym.make(
        "ConstructionPickPlace-ViT-v1",
        render_mode=None,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        num_envs=1,
        obj_type="brick",
    )

    env.reset(seed=0)
    uw = env.unwrapped

    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    # each entry: (short label, equal, max_abs_diff, n_differing_pixels)
    results = []

    # --- state 0: right after reset + brick pin, no step taken ---
    rgb_A0 = capture_dataset_style(uw)
    rgb_B0 = capture_test_style(uw)
    eq0, max0, ndiff0 = compare(rgb_A0, rgb_B0, "state 0: post-reset, pre-step",
                                 name_a="dataset-style", name_b="test-style")
    results.append(("post-reset\n(train vs test style)", eq0, max0, ndiff0))

    # --- state 1: after 5 zero-delta steps (gripper open) ---
    full_action = np.zeros((1, 7), dtype=np.float32)
    full_action[0, 6] = 1.0   # gripper open, matches world_to_base(zeros) == zeros
    for _ in range(5):
        env.step(full_action)

    rgb_A1 = capture_dataset_style(uw)
    rgb_B1 = capture_test_style(uw)
    eq1, max1, ndiff1 = compare(rgb_A1, rgb_B1, "state 1: after 5 zero-action steps",
                                 name_a="dataset-style", name_b="test-style")
    results.append(("after 5 steps\n(train vs test style)", eq1, max1, ndiff1))

    # --- optional: compare against dataset.npz frame 0, if present ---
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.npz")
    if os.path.exists(dataset_path):
        data = np.load(dataset_path)
        frame0 = data["images"][0]
        eq2, max2, ndiff2 = compare(frame0, rgb_A0, "dataset.npz frame 0 vs freshly captured state-0 image",
                                     name_a="dataset.npz[0]", name_b="fresh capture")
        print("  (nondeterministic render diffs possible across runs; not asserted)")
        results.append(("dataset.npz frame 0\n(vs fresh capture)", eq2, max2, ndiff2))
    else:
        print("\ndataset.npz not found next to this script, skipping frame-0 comparison")

    print()
    if eq0 and eq1:
        print("PASS: train-style and test-style captures are bit-identical at both states")
    else:
        print("FAIL: train-style and test-style captures diverge - see details above")

    env.close()

    # ------------------------------------------------------------------ plot
    # Palette: dataviz skill's validated reference palette (light chart surface).
    COL_BAR      = "#2a78d6"   # series-1 blue, single series per subplot
    COL_BASELINE = "#898781"
    COL_GRID     = "#e1e0d9"
    COL_TEXT     = "#0b0b0b"
    COL_GOOD     = "#0ca30c"   # status-good, used only for the PASS annotation

    labels     = [r[0] for r in results]
    max_diffs  = [r[2] for r in results]
    n_diffs    = [r[3] for r in results]
    total_px   = rgb_A0.shape[0] * rgb_A0.shape[1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), facecolor="#fcfcfb")

    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, axis="y", color=COL_GRID, linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COL_BASELINE)
        ax.tick_params(colors=COL_BASELINE)

    x = np.arange(len(labels))

    bars1 = ax1.bar(x, max_diffs, color=COL_BAR, width=0.5, zorder=3)
    ax1.set_ylim(0, 255)
    ax1.set_ylabel("max abs pixel diff (0-255 scale)", color=COL_TEXT)
    ax1.set_title("Max abs pixel diff", color=COL_TEXT, fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, color=COL_TEXT)
    for rect, val in zip(bars1, max_diffs):
        ax1.text(rect.get_x() + rect.get_width() / 2, max(val, 255 * 0.02), str(val),
                  ha="center", va="bottom", fontsize=10, color=COL_TEXT)

    bars2 = ax2.bar(x, n_diffs, color=COL_BAR, width=0.5, zorder=3)
    ax2.set_ylim(0, max(total_px * 0.05, 1))
    ax2.set_ylabel(f"differing pixels (of {total_px})", color=COL_TEXT)
    ax2.set_title("Differing pixel count", color=COL_TEXT, fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8, color=COL_TEXT)
    for rect, val in zip(bars2, n_diffs):
        ax2.text(rect.get_x() + rect.get_width() / 2, max(val, total_px * 0.05 * 0.02), str(val),
                  ha="center", va="bottom", fontsize=10, color=COL_TEXT)

    all_zero = all(v == 0 for v in max_diffs) and all(v == 0 for v in n_diffs)
    fig.suptitle(
        "Observation parity: train-style vs test-style image capture"
        + ("  — PASS (all diffs 0)" if all_zero else ""),
        color=(COL_GOOD if all_zero else COL_TEXT), fontsize=13,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_obs_parity.png")
    fig.savefig(out_png, dpi=150)
    print(f"[-] saved plot: {out_png}")


if __name__ == "__main__":
    main()
