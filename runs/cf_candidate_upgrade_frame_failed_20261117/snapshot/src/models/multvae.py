from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultVAE(nn.Module):
    """Liang et al. 2018: multinomial-likelihood VAE over a user's whole item set (fold-in at inference)."""

    def __init__(self, n_items: int, hidden: int = 600, latent: int = 200, dropout: float = 0.5):
        super().__init__()
        self.enc = nn.Linear(n_items, hidden)
        self.mu_logvar = nn.Linear(hidden, 2 * latent)
        self.dec1 = nn.Linear(latent, hidden)
        self.dec2 = nn.Linear(hidden, n_items)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.drop(F.normalize(x, dim=1))
        mu, logvar = self.mu_logvar(torch.tanh(self.enc(h))).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        logits = self.dec2(torch.tanh(self.dec1(z)))
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        return logits, kl
