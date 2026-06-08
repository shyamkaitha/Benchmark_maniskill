import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    raise ImportError("timm is required:  pip install timm")


class ViTPolicyTiny(nn.Module):
    """
    ViT-Tiny backbone (timm vit_tiny_patch16_224) with a 4-dim action head
    for behaviour-cloned pick-and-place.

    Input : (B, H, W, 3)  float32 in [0, 1]        (CHW or HWC accepted)
    Output: (B, 4)         [dx, dy, dz, gripper_cmd]  world frame, same format
                           as MLPPolicy in bc_pick_place_panda/models.py

    Action head mirrors MLPPolicy output scaling:
        pos  = 0.1 * tanh(...)   → EE delta in [-0.1, 0.1] m
        grip = tanh(...)          → gripper command in [-1, 1]

    Args:
        action_dim (int):  number of action dimensions (default 4)
        pretrained (bool): True  → start from ImageNet pretrained ViT weights
                           False → train from scratch (fair comparison with MLP)
    """

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(self, action_dim: int = 4, pretrained: bool = False):
        super().__init__()

        self.backbone = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            num_classes=0,           # strip classifier → output is (B, embed_dim)
        )
        embed_dim = self.backbone.num_features   # 192 for ViT-Tiny

        self.head = nn.Linear(embed_dim, action_dim)

        mean = torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1)
        std  = torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std",  std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, H, W, 3) float32 [0, 1]
        if x.dim() == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)             # → (B, 3, H, W)
        x = (x - self.mean) / self.std             # ImageNet normalisation
        features = self.backbone(x)                # (B, 192)
        out  = self.head(features)                 # (B, 4)
        pos  = 0.1 * torch.tanh(out[..., :3])     # EE delta  [-0.1, 0.1] m
        grip = torch.tanh(out[..., 3:])            # gripper   [-1,    1 ]
        return torch.cat([pos, grip], dim=-1)

    def mse_loss(self, target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        return nn.MSELoss()(pred, target)
