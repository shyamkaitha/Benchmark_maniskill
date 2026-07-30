import sys
import os
import time
from collections import deque
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "construction_sim"))
import envs.construction_primitive          # ensure primitive env is registered first
import gymnasium as gym
from mani_skill.utils.structs.pose import Pose as MSPose

import vit_env                              # registers ConstructionPickPlace-ViT-v1
from models import ViTChunkPolicy, weights_filename_chunk


# ------------------------------------------------------------------ config
# Must match the BACKBONE / PRETRAINED / CHUNK used in train_chunk.py
BACKBONE     = "dinov2_s14"
PRETRAINED   = True
CHUNK        = 8
WEIGHTS_FILE = weights_filename_chunk(BACKBONE, PRETRAINED)

# Temporal-ensembling weight decay (ACT-style): w_k = exp(-ENSEMBLE_M * k),
# k = how many steps ago the contributing chunk was predicted (k=0 = freshest).
ENSEMBLE_M = 0.1

# False (default) = temporal-ensembling closed-loop control (query every step,
# blend overlapping chunk predictions). True = open-loop: predict a chunk of
# CHUNK actions once, execute all CHUNK of them blind, then re-predict.
OPEN_LOOP = False

n_tests    = 10
n_steps    = 500
control_dt = 1.0 / 30.0

BIN_CENTER     = np.array([-0.35, -0.40, 0.0])
REACH_THRESH   = 0.09
GRIPPER_CLOSED = 0.02
LIFT_Z         = 0.28
CARRY_THRESH   = 0.06
LOWER_DONE_Z   = 0.11

BRICK_POS = np.array([0.0, -0.35, 0.05])

# ------------------------------------------------------------------ success metrics
# Investigation (see session notes) found envs/base_pick_place.py's evaluate()
# requires the brick's center within z in [-0.075, +0.075] around BIN_CENTER
# for 5 consecutive steps - but the scripted expert's own CARRY->RELEASE
# hand-off drops the brick at a resting height ~0.09m, just outside that
# band, giving ~0% strict success EVEN for a perfect policy. So report three
# metrics instead of just the strict one (env is NOT modified - this is a
# local, read-only re-implementation of the same bounds check):
#   1. strict       - uw.evaluate()["success"] exactly as in test_policy.py
#   2. lift_proxy   - brick_pos[2] >= LIFT_PROXY_HEIGHT at any point ("picked up")
#   3. widened      - same x/y/gripper/5-consecutive-steps check as evaluate(),
#                      but z ceiling relaxed to WIDENED_Z_HIGH to accommodate
#                      the observed rim-resting height ("placed near the bin")
BIN_INTERIOR      = np.array([0.25, 0.20, 0.15])   # must match base_pick_place.py
LIFT_PROXY_HEIGHT = 0.15
WIDENED_Z_HIGH    = 0.10
_BIN_LOW          = BIN_CENTER - BIN_INTERIOR / 2
_BIN_HIGH_WIDENED = (BIN_CENTER + BIN_INTERIOR / 2)
_BIN_HIGH_WIDENED[2] = WIDENED_Z_HIGH


def world_to_base(v):
    """World-frame delta → robot base frame (Panda base rotated -90 deg around Z)."""
    return np.array([-v[1], v[0], v[2]])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def run_episode(env, uw, model, device, n_steps, ensembling=True, m=ENSEMBLE_M):
    """
    Closed-loop rollout with either ACT-style temporal ensembling
    (ensembling=True) or open-loop chunk execution (ensembling=False).

    Returns a dict with three success metrics (see module docstring above),
    the step of first grasp-lift (or None), and the final brick position -
    so a failure can be attributed to "never grasped" vs "grasped but
    misplaced" vs "placed but outside the widened band".
    """
    history = deque(maxlen=CHUNK)   # ensembling mode: (t_predicted, pos_chunk, grip_chunk)
    pending_chunk  = None           # open-loop mode: (pos_chunk, grip_chunk)
    pending_offset = 0

    success_strict    = False
    success_liftproxy = False
    success_widened   = False
    first_lift_step   = None
    widened_streak    = 0
    final_brick_pos   = None
    final_t           = -1

    for t in range(n_steps):

        # --- display phase (heuristic, same as test_policy.py) ---
        ee_pos    = uw._get_ee_pos()[0].cpu().numpy()
        brick_pos = uw._target_object.pose.p[0].cpu().numpy()
        gripper_q = uw.agent.robot.get_qpos()[0, -1].cpu().item()

        dist_ee_brick = np.linalg.norm(ee_pos - brick_pos)
        dist_xy_bin   = np.linalg.norm(ee_pos[:2] - BIN_CENTER[:2])

        # --- lift-proxy metric: brick ever off the ground ---
        if not success_liftproxy and brick_pos[2] >= LIFT_PROXY_HEIGHT:
            success_liftproxy = True
            first_lift_step   = t

        # --- widened-placement metric: same bounds check as evaluate(), but
        #     with the z ceiling relaxed to WIDENED_Z_HIGH (see module docstring) ---
        in_bin_widened = bool(np.all((brick_pos >= _BIN_LOW) & (brick_pos <= _BIN_HIGH_WIDENED)))
        gripper_open_flag = gripper_q > 0.035   # same threshold evaluate() uses
        widened_streak = widened_streak + 1 if (in_bin_widened and gripper_open_flag) else 0
        if widened_streak >= 5:
            success_widened = True

        final_brick_pos = brick_pos
        final_t = t

        if dist_ee_brick > REACH_THRESH:
            phase = "REACH"
        elif gripper_q > GRIPPER_CLOSED:
            phase = "GRASP"
        elif ee_pos[2] < LIFT_Z:
            phase = "LIFT"
        elif dist_xy_bin > CARRY_THRESH:
            phase = "CARRY"
        elif ee_pos[2] > LOWER_DONE_Z:
            phase = "LOWER"
        else:
            phase = "RELEASE"

        print(f"  step {t:3d} | {phase:<8} | dist->brick: {dist_ee_brick:.3f} m"
              f" | gripper_q: {gripper_q:.3f} | ee_z: {ee_pos[2]:.3f}")

        # --- query the chunk policy: every step when ensembling, every
        #     CHUNK steps when open-loop ---
        need_query = ensembling or (pending_chunk is None) or (pending_offset >= CHUNK)
        if need_query:
            # Must call on uw (unwrapped) - the gym TimeLimitWrapper does not expose get_obs()
            obs = uw.get_obs()
            rgb = obs["sensor_data"]["base_camera"]["rgb"][0]      # (224, 224, 3) uint8 tensor
            img = rgb.float().unsqueeze(0) / 255.0                 # (1, 224, 224, 3) float32 [0,1]
            img = img.to(device)

            with torch.no_grad():
                pos_pred, grip_logits_pred = model(img)            # (1,CHUNK,3), (1,CHUNK)

            pos_chunk  = pos_pred[0].cpu().numpy()                  # (CHUNK, 3)
            grip_chunk = grip_logits_pred[0].cpu().numpy()          # (CHUNK,)

            if ensembling:
                history.append((t, pos_chunk, grip_chunk))
            else:
                pending_chunk  = (pos_chunk, grip_chunk)
                pending_offset = 0

        if ensembling:
            # weighted average over every past chunk that still covers time t
            candidates, weights = [], []
            for (s, pc, gc) in history:
                k = t - s
                if 0 <= k < CHUNK:
                    candidates.append(pc[k])
                    weights.append(np.exp(-m * k))
            weights = np.array(weights)
            weights = weights / weights.sum()
            executed_pos = (np.array(candidates) * weights[:, None]).sum(axis=0)   # (3,)
            grip_logit = history[-1][2][0]   # freshest prediction's offset-0 logit (not ensembled)
        else:
            pc, gc = pending_chunk
            executed_pos = pc[pending_offset]
            grip_logit   = gc[pending_offset]
            pending_offset += 1

        grip_p   = sigmoid(grip_logit)
        grip_cmd = 1.0 if grip_p > 0.5 else -1.0   # binary threshold, no intermediate values

        print(f"    executed: dx={executed_pos[0]:+.4f} dy={executed_pos[1]:+.4f} "
              f"dz={executed_pos[2]:+.4f}  grip_p={grip_p:.3f}  grip_cmd={grip_cmd:+.1f}")

        # Policy outputs world-frame delta; convert to robot base frame for IK
        action_3d_base = world_to_base(executed_pos)

        # --- build full 7-dim Panda action ---
        full_action        = np.zeros((1, 7), dtype=np.float32)
        full_action[0, :3] = action_3d_base
        full_action[0, 6]  = grip_cmd

        env.step(full_action)
        env.render()
        time.sleep(control_dt)

        # --- check strict success (uw.evaluate(), exactly as test_policy.py);
        #     this is the only metric that ends the episode early, so its
        #     control-flow role matches the original test_policy.py exactly ---
        info = uw.evaluate()
        if info["success"].any():
            success_strict = True
            print(f"  STRICT SUCCESS at step {t}!")
            break

    return dict(
        success_strict=success_strict, success_liftproxy=success_liftproxy,
        success_widened=success_widened, first_lift_step=first_lift_step,
        final_brick_pos=final_brick_pos, final_t=final_t,
    )


# ------------------------------------------------------------------ environment
env = gym.make(
    "ConstructionPickPlace-ViT-v1",
    render_mode="human",
    obs_mode="rgb",
    control_mode="pd_ee_delta_pose",
    num_envs=1,
    obj_type="brick",
)

# ------------------------------------------------------------------ load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ViTChunkPolicy(backbone=BACKBONE, chunk_size=CHUNK, pretrained=False)
model.load_state_dict(torch.load(WEIGHTS_FILE, weights_only=True))
model.to(device)
model.eval()

print(f"[-] loaded {WEIGHTS_FILE}  (backbone={BACKBONE}, chunk={CHUNK}, "
      f"mode={'OPEN_LOOP' if OPEN_LOOP else 'TEMPORAL_ENSEMBLE (m=' + str(ENSEMBLE_M) + ')'})")

# ------------------------------------------------------------------ test loop
n_strict = n_liftproxy = n_widened = 0

for test_idx in range(n_tests):

    env.reset()
    uw = env.unwrapped

    # Match the exact brick pose used during data collection
    _pos  = torch.tensor([BRICK_POS], dtype=torch.float32).to(uw.device)
    _quat = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32).to(uw.device)
    uw._target_object.set_pose(MSPose.create_from_pq(_pos, _quat))

    print(f"\n--- episode {test_idx + 1}/{n_tests} ---")

    result = run_episode(env, uw, model, device, n_steps, ensembling=not OPEN_LOOP)
    n_strict    += result["success_strict"]
    n_liftproxy += result["success_liftproxy"]
    n_widened   += result["success_widened"]

    # attribute the outcome: never grasped vs grasped-but-misplaced vs placed-outside-widened-band
    if not result["success_liftproxy"]:
        outcome = "NEVER GRASPED (brick never reached lift-proxy height)"
    elif not result["success_widened"]:
        outcome = "GRASPED BUT MISPLACED (lifted, but never settled in the widened band)"
    elif not result["success_strict"]:
        outcome = "PLACED BUT OUTSIDE STRICT BAND (widened success, but not the strict env check)"
    else:
        outcome = "STRICT SUCCESS"

    print(f"  episode {test_idx + 1} result: {outcome}")
    print(f"    first_lift_step={result['first_lift_step']}  "
          f"final_t={result['final_t']}  final_brick_pos={np.round(result['final_brick_pos'], 3)}")
    print(f"    strict={result['success_strict']}  lift_proxy={result['success_liftproxy']}  "
          f"widened={result['success_widened']}")

env.close()

print(f"\n{'=' * 60}")
print(f"strict success (env evaluate()) : {n_strict}/{n_tests}")
print(f"grasp-lift proxy (brick picked up)  : {n_liftproxy}/{n_tests}")
print(f"widened placement (z<={WIDENED_Z_HIGH}) : {n_widened}/{n_tests}")
print(f"{'=' * 60}")
