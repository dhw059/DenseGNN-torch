"""Small evidential regression head used by DenseGNN variants."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialHead(nn.Module):
    """Normal-Inverse-Gamma output head: gamma, nu, alpha, beta."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, g):
        raw = self.net(g)
        gamma = raw[:, 0:1]
        nu = F.softplus(raw[:, 1:2]) + 1e-6
        alpha = F.softplus(raw[:, 2:3]) + 1.001
        beta = F.softplus(raw[:, 3:4]) + 1e-6
        return gamma, nu, alpha, beta


def nig_nll_loss(y, gamma, nu, alpha, beta):
    """NIG negative log likelihood from Amini et al. 2020."""
    nu = nu.clamp(min=1e-6)
    alpha = alpha.clamp(min=1.001)
    beta = beta.clamp(min=1e-6)
    two_b_lambda = 2.0 * beta * (1.0 + nu)
    nll = (
        0.5 * torch.log(torch.as_tensor(math.pi, device=y.device, dtype=y.dtype) / nu)
        - alpha * torch.log(two_b_lambda)
        + (alpha + 0.5) * torch.log(nu * (y - gamma) ** 2 + two_b_lambda)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    return nll.mean()


def nig_reg(y, gamma, nu, alpha):
    """Evidence regularizer that penalizes confident wrong predictions."""
    return (torch.abs(y - gamma) * (2.0 * nu + alpha)).mean()
