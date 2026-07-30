import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    raise ImportError("timm is required:  pip install timm")


# ------------------------------------------------------------------ backbone registry
# Maps a short backbone key -> timm model id + normalisation stats.
#
# mean/std are hardcoded per backbone (rather than read from timm's
# pretrained_cfg at runtime) so they can never silently drift:
#   - "vit_tiny" keeps the original (0.485/0.456/0.406, 0.229/0.224/0.225)
#     ImageNet stats this repo has always used, so the existing
#     model_weights / model_weights_pretrained checkpoints (whose linear
#     heads were fit on features computed under this exact normalisation)
#     stay valid. Note: timm's actual AugReg checkpoint for this model was
#     pretrained with (0.5, 0.5, 0.5) stats, not these - but changing it now
#     would invalidate the existing trained heads, so it's kept as-is.
#   - "dinov2_s14" and "clip_b16" have no prior checkpoints to preserve, so
#     they use each model's real pretrained_cfg mean/std (verified via
#     timm.create_model(...).pretrained_cfg).
BACKBONES = {
    "vit_tiny": dict(
        timm_id="vit_tiny_patch16_224",
        timm_kwargs={},
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "dinov2_s14": dict(
        timm_id="vit_small_patch14_dinov2.lvd142m",
        # DINOv2 is natively trained at 518x518; dynamic_img_size lets timm
        # interpolate its position embeddings down to our 224x224 input.
        timm_kwargs=dict(dynamic_img_size=True),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "clip_b16": dict(
        timm_id="vit_base_patch16_clip_224.openai",
        timm_kwargs={},
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
}


def weights_filename(backbone: str, pretrained: bool) -> str:
    """
    Checkpoint filename for a given (backbone, pretrained) combo.

    "vit_tiny" keeps the original unsuffixed names (model_weights /
    model_weights_pretrained) so existing checkpoints on disk keep loading
    unchanged; the two new backbones get their own suffixed names so all
    three can coexist without overwriting each other.
    """
    suffix = "_pretrained" if pretrained else ""
    if backbone == "vit_tiny":
        return f"model_weights{suffix}"
    return f"model_weights_{backbone}{suffix}"


class ViTPolicy(nn.Module):
    """
    Frozen pretrained ViT backbone (timm) with a 4-dim action head for
    behaviour-cloned pick-and-place.

    Supported backbones (see BACKBONES above):
        "vit_tiny"   - ViT-Tiny/16, ImageNet-pretrained   (embed_dim 192)
        "dinov2_s14" - DINOv2 ViT-S/14                    (embed_dim 384)
        "clip_b16"   - CLIP ViT-B/16, OpenAI-pretrained   (embed_dim 768)

    Input : (B, H, W, 3)  float32 in [0, 1]        (CHW or HWC accepted)
    Output: (B, 4)         [dx, dy, dz, gripper_cmd]  world frame, same format
                           as MLPPolicy in bc_pick_place_panda/models.py

    Action head mirrors MLPPolicy output scaling:
        pos  = 0.1 * tanh(...)   → EE delta in [-0.1, 0.1] m
        grip = tanh(...)          → gripper command in [-1, 1]

    Args:
        backbone (str):    key into BACKBONES (default "vit_tiny")
        action_dim (int):  number of action dimensions (default 4)
        pretrained (bool): True  → start from pretrained backbone weights
                           False → train from scratch (fair comparison with MLP)
    """

    def __init__(self, backbone: str = "vit_tiny", action_dim: int = 4, pretrained: bool = True):
        super().__init__()

        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {list(BACKBONES)}")
        cfg = BACKBONES[backbone]
        self.backbone_key = backbone

        self.backbone = timm.create_model(
            cfg["timm_id"],
            pretrained=pretrained,
            num_classes=0,           # strip classifier → output is (B, embed_dim)
            **cfg["timm_kwargs"],
        )
        embed_dim = self.backbone.num_features   # 192/384/768 depending on backbone

        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

        # Backbone-specific normalisation (e.g. CLIP's mean/std differ from
        # ImageNet's) - see BACKBONES above for why these are hardcoded.
        mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        std  = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std",  std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, H, W, 3) float32 [0, 1]
        if x.dim() == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)             # → (B, 3, H, W)
        x = (x - self.mean) / self.std             # backbone-specific normalisation
        features = self.backbone(x)                # (B, embed_dim)
        out  = self.head(features)                 # (B, action_dim)
        pos  = 0.1 * torch.tanh(out[..., :3])     # EE delta  [-0.1, 0.1] m
        grip = torch.tanh(out[..., 3:])            # gripper   [-1,    1 ]
        return torch.cat([pos, grip], dim=-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()   # backbone stays frozen regardless of model.train()
        return self

    def mse_loss(self, target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        # Gripper labels flip sharply (+1 <-> -1) around the grasp moment while
        # the input image barely changes, so an unweighted MSE lets the model
        # settle near 0 on that dim. Upweight it so it's pushed to commit.
        GRIP_WEIGHT = 1.0
        pos_mse  = nn.MSELoss()(pred[..., :3], target[..., :3])
        grip_mse = nn.MSELoss()(pred[..., 3:], target[..., 3:])
        return pos_mse + GRIP_WEIGHT * grip_mse


class ViTPolicyTiny(ViTPolicy):
    """Backwards-compatible alias for the original ViT-Tiny-only policy."""

    def __init__(self, action_dim: int = 4, pretrained: bool = True):
        super().__init__(backbone="vit_tiny", action_dim=action_dim, pretrained=pretrained)


def weights_filename_chunk(backbone: str, pretrained: bool) -> str:
    """Checkpoint filename for a ViTChunkPolicy (backbone, pretrained) combo.

    Always suffixed with "_chunk" so it can never collide with a
    weights_filename(...) checkpoint for the same backbone (different head
    shape - a chunk checkpoint must never be loadable into ViTPolicy or
    vice versa).
    """
    suffix = "_pretrained" if pretrained else ""
    return f"model_weights_chunk_{backbone}{suffix}"


class ViTChunkPolicy(nn.Module):
    """
    Frozen pretrained ViT backbone (timm) - same backbone machinery as
    ViTPolicy - with an action-chunking head (predicts CHUNK future steps
    per forward pass, à la ACT) and a separate binary-classification head
    for the gripper instead of a tanh-regressed scalar.

    Supported backbones: see BACKBONES above.

    Input : (B, H, W, 3)  float32 in [0, 1]        (CHW or HWC accepted)
    Output: (pos, grip_logits)
        pos:         (B, chunk_size, 3)  = 0.1 * tanh(...)   EE delta [-0.1, 0.1] m
        grip_logits: (B, chunk_size)     raw logits (no activation - use
                                          BCEWithLogitsLoss / sigmoid at inference)

    Args:
        backbone (str):    key into BACKBONES (default "vit_tiny")
        chunk_size (int):  number of future steps predicted per forward pass
        pretrained (bool): True  → start from pretrained backbone weights
                           False → train from scratch
    """

    def __init__(self, backbone: str = "vit_tiny", chunk_size: int = 8, pretrained: bool = True):
        super().__init__()

        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {list(BACKBONES)}")
        cfg = BACKBONES[backbone]
        self.backbone_key = backbone
        self.chunk_size = chunk_size

        self.backbone = timm.create_model(
            cfg["timm_id"],
            pretrained=pretrained,
            num_classes=0,           # strip classifier → output is (B, embed_dim)
            **cfg["timm_kwargs"],
        )
        embed_dim = self.backbone.num_features   # 192/384/768 depending on backbone

        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        # Two independent heads (grouped under one module so "head params
        # only" optimizers can just do self.heads.parameters()).
        self.heads = nn.ModuleDict(dict(
            pos=nn.Linear(embed_dim, chunk_size * 3),
            grip=nn.Linear(embed_dim, chunk_size),
        ))

        # Backbone-specific normalisation - see BACKBONES above for why
        # these are hardcoded rather than read from pretrained_cfg.
        mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        std  = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std",  std)

    def forward(self, x: torch.Tensor):
        # Accept (B, H, W, 3) float32 [0, 1]
        if x.dim() == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)             # → (B, 3, H, W)
        x = (x - self.mean) / self.std             # backbone-specific normalisation
        features = self.backbone(x)                # (B, embed_dim)

        pos = 0.1 * torch.tanh(self.heads["pos"](features))  # (B, chunk_size*3), EE delta [-0.1, 0.1] m
        pos = pos.view(-1, self.chunk_size, 3)

        grip_logits = self.heads["grip"](features)            # (B, chunk_size) raw logits

        return pos, grip_logits

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()   # backbone stays frozen regardless of model.train()
        return self

    def loss(self, pos_pred: torch.Tensor, grip_logits: torch.Tensor,
              pos_target: torch.Tensor, grip_target: torch.Tensor):
        """
        pos_pred, pos_target : (B, chunk_size, 3)
        grip_logits          : (B, chunk_size) raw logits
        grip_target           : (B, chunk_size) in {-1, +1} (same convention
                                 as ViTPolicy's action labels)

        Returns (total, mse, bce) so callers can log the two parts
        separately; total = mse + bce (equal weight).
        """
        mse = nn.MSELoss()(pos_pred, pos_target)

        grip_target_01 = (grip_target + 1.0) / 2.0   # {-1,+1} -> {0,1}
        bce = nn.BCEWithLogitsLoss()(grip_logits, grip_target_01)

        total = mse + bce
        return total, mse, bce
