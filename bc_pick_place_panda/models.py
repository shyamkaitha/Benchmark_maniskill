import torch
import torch.nn as nn


class MLPPolicy(nn.Module):

    def __init__(self, state_dim=10, hidden_dim=128, action_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        out  = self.net(x)
        pos  = 0.1 * torch.tanh(out[..., :3])  # EE position delta  [-0.1, 0.1]
        grip = torch.tanh(out[..., 3:])          # gripper command    [-1,   1  ]
        return torch.cat([pos, grip], dim=-1)

    def mse_loss(self, target, pred):
        return nn.MSELoss()(pred, target)
