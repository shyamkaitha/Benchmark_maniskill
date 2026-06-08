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
        return self.net(x)

    def mse_loss(self, targets, predictions):
        return nn.MSELoss()(predictions, targets)
