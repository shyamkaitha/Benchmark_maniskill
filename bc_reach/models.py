import torch
import torch.nn as nn


class MLPPolicy(nn.Module):

    def __init__(self, state_dim=6, hidden_dim=64, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return 0.1 * torch.tanh(self.net(x))

    def mse_loss(self, target, pred):
        return nn.MSELoss()(pred, target)
