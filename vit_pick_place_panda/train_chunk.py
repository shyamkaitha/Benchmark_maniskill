import numpy as np
import torch
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader, TensorDataset

from models import ViTChunkPolicy, weights_filename_chunk
from train_policy import precompute_features   # reused as-is; train_policy.py NOT modified


# ------------------------------------------------------------------ config
BACKBONE   = "dinov2_s14"
PRETRAINED = True
CHUNK      = 8

WEIGHTS_FILE = weights_filename_chunk(BACKBONE, PRETRAINED)


# ------------------------------------------------------------------ dataset
class ChunkedData(Dataset):
    """
    Loads dataset_dart.npz (images, actions, episode_ids) and builds, once
    up front, a (chunk_size, 4) action-chunk target per frame: for frame i
    in episode e, target = actions[i : i+chunk_size] clipped to episode e's
    boundary, padded by repeating episode e's FINAL action so every index
    (including the last few frames of an episode) has a full chunk.
    """

    def __init__(self, loadname, chunk_size=CHUNK):
        data = np.load(loadname)
        self.images     = data["images"]                    # (N, 224, 224, 3) uint8
        actions         = data["actions"]                    # (N, 4) float32
        episode_ids     = data["episode_ids"]                 # (N,) int32
        self.chunk_size = chunk_size

        N = len(actions)

        # episode_ids is produced in collection order (non-decreasing), so the
        # last index of each episode is simply the last position at which
        # that episode id is seen.
        last_idx_of = {}
        for i in range(N):
            last_idx_of[int(episode_ids[i])] = i

        targets = np.zeros((N, chunk_size, 4), dtype=np.float32)
        for i in range(N):
            j_max = last_idx_of[int(episode_ids[i])]
            end   = min(i + chunk_size, j_max + 1)
            seg   = actions[i:end]
            if len(seg) < chunk_size:
                pad = np.repeat(actions[j_max][None, :], chunk_size - len(seg), axis=0)
                seg = np.concatenate([seg, pad], axis=0)
            targets[i] = seg

        self.targets = targets   # (N, chunk_size, 4) float32
        n_episodes = len(set(episode_ids.tolist()))
        print(f"imported DART dataset of length: {N}  ({n_episodes} episodes, chunk_size={chunk_size})")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Convert uint8 [0, 255] → float32 [0, 1]; keep HWC layout for model
        img = torch.from_numpy(self.images[idx].copy()).float() / 255.0   # (224, 224, 3)
        tgt = torch.from_numpy(self.targets[idx].copy())                  # (chunk_size, 4)
        return img, tgt


# ------------------------------------------------------------------ training
def train_chunk_model(loadname="dataset_dart.npz"):

    print(f"[-] training ViTChunkPolicy  (backbone={BACKBONE}, pretrained={PRETRAINED}, chunk={CHUNK})")
    EPOCH      = 100
    LR         = 1e-4
    BATCH_SIZE = 32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[-] using device: {device}")
    use_amp = device.type == "cuda"

    model     = ViTChunkPolicy(backbone=BACKBONE, chunk_size=CHUNK, pretrained=PRETRAINED).to(device)
    optimizer = torch.optim.Adam(model.heads.parameters(), lr=LR)   # head params only
    scaler    = GradScaler(device.type, enabled=use_amp)

    print("[-] loading data:", loadname)
    train_data = ChunkedData(loadname, chunk_size=CHUNK)

    # The backbone is fully frozen and doesn't depend on chunking (only the
    # action TARGETS are chunked, not the images) - so its per-image output
    # never changes across epochs. Cache it once, exactly as train_policy.py
    # does for ViTPolicy, and train only the two heads on the cached features.
    print("[-] precomputing frozen backbone features...")
    features, targets = precompute_features(model, train_data, device, batch_size=32)
    print(f"[-] cached features: {tuple(features.shape)}  targets: {tuple(targets.shape)}")

    feature_data = TensorDataset(features, targets)
    loader = DataLoader(
        dataset=feature_data, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=use_amp,
    )

    model.train()
    last_total = last_mse = last_bce = None

    for epoch in range(EPOCH + 1):
        epoch_total = epoch_mse = epoch_bce = 0.0
        n_batches = 0

        for feats, tgt in loader:
            feats, tgt = feats.to(device), tgt.to(device)
            pos_target  = tgt[..., :3]     # (B, CHUNK, 3)
            grip_target = tgt[..., 3]      # (B, CHUNK)   in {-1, +1}

            optimizer.zero_grad()
            with autocast(device.type, enabled=use_amp):
                pos_out     = 0.1 * torch.tanh(model.heads["pos"](feats)).view(-1, CHUNK, 3)
                grip_logits = model.heads["grip"](feats)
                total, mse, bce = model.loss(pos_out, grip_logits, pos_target, grip_target)

            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_total += total.item()
            epoch_mse   += mse.item()
            epoch_bce   += bce.item()
            n_batches   += 1

        last_total, last_mse, last_bce = epoch_total / n_batches, epoch_mse / n_batches, epoch_bce / n_batches

        if epoch % 10 == 0:
            print(f"epoch {epoch:4d} | total={last_total:.5f}  mse={last_mse:.5f}  bce={last_bce:.5f}")
            torch.save(model.state_dict(), WEIGHTS_FILE)

    torch.save(model.state_dict(), WEIGHTS_FILE)
    print(f"\n[-] final losses: total={last_total:.5f}  mse={last_mse:.5f}  bce={last_bce:.5f}")
    print(f"[-] saved checkpoint: {WEIGHTS_FILE}")

    return model


if __name__ == "__main__":
    train_chunk_model("dataset_dart.npz")
