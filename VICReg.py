import torch
import torch.nn as nn
import torch.nn.functional as F

def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

class VICLoss(nn.Module):
    def __init__(
        self, 
        input_dim=64, 
        expand_dim=256, 
        sim_coeff=25.0, 
        std_coeff=25.0, 
        cov_coeff=1.0,
        pooling='mean'
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.pooling = pooling
        self.expand_dim = expand_dim

        self.projector = nn.Sequential(
            nn.Linear(input_dim, expand_dim),
            nn.BatchNorm1d(expand_dim),
            nn.ReLU(),
            nn.Linear(expand_dim, expand_dim),
            nn.BatchNorm1d(expand_dim),
            nn.ReLU(),
            nn.Linear(expand_dim, expand_dim)
        ).cuda()

    def get_seq_representation(self, x):
        if self.pooling == 'mean':
            return x.mean(dim=1)
        elif self.pooling == 'last':
            return x[:, -1, :]
        else:
            raise ValueError("Pooling mode must be 'mean' or 'last'")

    def forward(self, ori, aug):
        repr_ori = self.get_seq_representation(ori)
        repr_aug = self.get_seq_representation(aug)

        z_ori = self.projector(repr_ori)
        z_aug = self.projector(repr_aug)

        repr_loss = F.mse_loss(z_ori, z_aug)

        batch_size = z_ori.shape[0]
        
        z_ori = z_ori - z_ori.mean(dim=0)
        z_aug = z_aug - z_aug.mean(dim=0)

        std_ori = torch.sqrt(z_ori.var(dim=0) + 0.0001)
        std_aug = torch.sqrt(z_aug.var(dim=0) + 0.0001)
        
        std_loss = torch.mean(F.relu(1 - std_ori)) + torch.mean(F.relu(1 - std_aug))

        cov_ori = (z_ori.T @ z_ori) / (batch_size - 1)
        cov_aug = (z_aug.T @ z_aug) / (batch_size - 1)

        cov_loss = off_diagonal(cov_ori).pow_(2).sum().div(self.expand_dim) + \
                   off_diagonal(cov_aug).pow_(2).sum().div(self.expand_dim)

        loss = (
            self.sim_coeff * repr_loss
            + self.std_coeff * std_loss
            + self.cov_coeff * cov_loss
        )

        return loss