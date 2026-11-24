from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import nn

from src.models.attention_rec import HistoryAttentionRec


class Architecture(StrEnum):
    ATTENTION = "attention"
    LATENT_CROSS = "latent-cross"


@dataclass(frozen=True, slots=True)
class InvalidLatentConfiguration(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class LatentCrossConfig:
    n_items: int
    d: int = 128
    layers: int = 2
    heads: int = 4
    dropout: float = 0.2
    num_latents: int = 8
    use_rating: bool = True
    use_id: bool = True

    def __post_init__(self) -> None:
        if min(self.n_items, self.d, self.layers, self.heads, self.num_latents) < 1:
            raise InvalidLatentConfiguration("latent-cross dimensions and layer count must be positive")
        if self.d % self.heads:
            raise InvalidLatentConfiguration("latent-cross d must be divisible by heads")
        if not 0 <= self.dropout < 1:
            raise InvalidLatentConfiguration("latent-cross dropout must be in [0, 1)")


class LatentCrossRec(HistoryAttentionRec):
    def __init__(self, config: LatentCrossConfig, item_feat: torch.Tensor | None = None,
                 item_tokens: torch.Tensor | None = None) -> None:
        super().__init__(
            config.n_items, d=config.d, n_heads=config.heads, dropout=config.dropout,
            pooling="latent-cross", item_feat=item_feat, item_tokens=item_tokens,
            use_rating=config.use_rating, use_id=config.use_id,
        )
        self.latents = nn.Parameter(torch.randn(1, config.num_latents, config.d) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerDecoderLayer(
                config.d, config.heads, 4 * config.d, config.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(config.layers)
        ])

    def encode(self, items: torch.Tensor, ratings: torch.Tensor, table: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memory, is_pad = self.history_inputs(items, ratings, table)
        latents = self.latents.expand(items.shape[0], -1, -1)
        for block in self.blocks:
            latents = block(latents, memory, memory_key_padding_mask=is_pad)
        return self.out_norm(latents.mean(dim=1)), memory, is_pad
