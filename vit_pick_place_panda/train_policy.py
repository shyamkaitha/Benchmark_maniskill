import torch
import numpy as np
from models import ViTPolicyTiny
from torch.utils.data import Dataset, DataLoader


# ------------------------------------------------------------------ config
# Toggle this flag to compare both training regimes:
#   False → train from scratch  (fair comparison with MLP, same starting point)
#   True  → ImageNet pretrained (exploits ViT transfer learning)
PRETRAINED = False

WEIGHTS_FILE = "model_weights_pretrained" if PRETRAINED else "model_weights"


# ------------------------------------------------------------------ dataset
class MyData(Dataset):

    def __init__(self, loadname):
        data = np.load(loadname)
        self.images  = data["images"]    # (N, 224, 224, 3) uint8
        self.actions = data["actions"]   # (N, 4) float32
        print("imported dataset of length:", len(self.images))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Convert uint8 [0, 255] → float32 [0, 1]; keep HWC layout for model
        img = torch.from_numpy(self.images[idx].copy()).float() / 255.0  # (224, 224, 3)
        act = torch.from_numpy(self.actions[idx].copy())                 # (4,)
        return img, act


# ------------------------------------------------------------------ training
def train_model(loadname):

    print("[-] training ViT policy  (pretrained =", PRETRAINED, ")")
    EPOCH = 100
    LR    = 0.001

    # ViT training benefits significantly from GPU; fall back to CPU if unavailable
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[-] using device: {device}")

    model     = ViTPolicyTiny(action_dim=4, pretrained=PRETRAINED).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scaler    = torch.amp.GradScaler("cuda")   # scales loss to prevent fp16 underflow

    print("[-] loading data:", loadname)
    train_data = MyData(loadname)

    # Fixed batch size for GPU memory compatibility with 224x224 images.
    # (MLP used len/10 which reaches ~1600 samples per batch — far too large
    # for image batches. 32 is a standard ViT training batch size.)
    BATCH_SIZE = 64
    print("my batch size is:", BATCH_SIZE)
    train_set  = DataLoader(
        dataset=train_data, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"),
    )

    for epoch in range(EPOCH + 1):
        for imgs, acts in train_set:
            imgs, acts = imgs.to(device), acts.to(device)

            with torch.amp.autocast("cuda"):        # forward in fp16 → ~2x faster on RTX
                preds = model(imgs)
                loss  = model.mse_loss(acts, preds)

            optimizer.zero_grad()
            scaler.scale(loss).backward()          # scaled gradients prevent fp16 underflow
            scaler.step(optimizer)
            scaler.update()

        if epoch % 10 == 0:
            print(epoch, loss.item())
        if epoch % 500 == 0:
            torch.save(model.state_dict(), WEIGHTS_FILE)

    return model


if __name__ == "__main__":
    train_model("dataset.npz")
