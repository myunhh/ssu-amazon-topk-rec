from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class HistoryAttentionRec(nn.Module):
    def __init__(
        self,
        n_items: int,
        d: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        pooling: str = "attention",
        item_feat: torch.Tensor | None = None,
        item_tokens: torch.Tensor | None = None,
        use_rating: bool = True,
        pos: str = "none",
        max_len: int = 64,
        use_id: bool = True,
        cross: bool = False,
        cg_bias: str | None = None,
        cross_k: int = 200,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.cross, self.cross_k = cross, cross_k
        if cross:
            self.cq, self.ck, self.cv = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.cg_B = np.load(cg_bias, mmap_mode="r") if cg_bias else None
        if cg_bias:
            self.cg_gamma = nn.Parameter(torch.full((n_heads,), 0.5))
        self.n_items = n_items
        self.pad = n_items
        self.pooling = pooling
        self.use_rating = use_rating
        self.use_id = use_id
        self.item_emb = nn.Embedding(n_items, d)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        self.rating_emb = nn.Embedding(6, d, padding_idx=0)
        nn.init.normal_(self.rating_emb.weight, std=0.02)
        if item_feat is not None:
            self.register_buffer("item_feat", item_feat.float())
            self.meta_proj = nn.Linear(item_feat.shape[1], d, bias=False)
        else:
            self.item_feat = None
        if item_tokens is not None:
            self.register_buffer("item_tokens", item_tokens.long())
            self.token_emb = nn.Embedding(int(item_tokens.max()) + 1, d, padding_idx=0)
            nn.init.normal_(self.token_emb.weight, std=0.02)
        else:
            self.item_tokens = None
        self.pos_emb = nn.Embedding(max_len, d) if pos == "recency" else None
        if self.pos_emb is not None:
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.in_drop = nn.Dropout(dropout)
        if pooling == "attention":
            self.user_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d, n_heads, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu"
            )
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        elif pooling == "mean":
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        elif pooling != "latent-cross":
            raise ValueError(f"unknown pooling {pooling}")
        self.out_norm = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(n_items))

    def item_table(self) -> torch.Tensor:
        table = self.item_emb.weight if self.use_id else torch.zeros_like(self.item_emb.weight)
        if self.item_feat is not None:
            table = table + self.meta_proj(self.item_feat)
        if self.item_tokens is not None:
            table = table + self.token_emb(self.item_tokens).sum(1)
        return table

    def cg_mask(self, items: torch.Tensor) -> torch.Tensor:
        """Additive attention mask over [USER] + history: per-head scaled Content-Gram weights, -inf on padded keys."""
        idx = items.clamp(max=self.n_items - 1).cpu().numpy()
        g = torch.from_numpy(np.asarray(self.cg_B[idx[:, :, None], idx[:, None, :]], dtype=np.float32)).to(items.device)
        b, L = items.shape
        bias = torch.zeros(b, self.n_heads, L + 1, L + 1, device=items.device)
        bias[:, :, 1:, 1:] = g.unsqueeze(1) * self.cg_gamma.view(1, -1, 1, 1)
        is_pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=items.device), items == self.pad], dim=1)
        bias = bias.masked_fill(is_pad.view(b, 1, 1, L + 1), float("-inf"))
        return bias.reshape(b * self.n_heads, L + 1, L + 1)

    def user_vec(self, items: torch.Tensor, ratings: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        return self.encode(items, ratings, table)[0]

    def history_inputs(self, items: torch.Tensor, ratings: torch.Tensor, table: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        is_pad = items == self.pad
        x = table[items.clamp(max=self.n_items - 1)]
        if self.use_rating:
            x = x + self.rating_emb(ratings)
        if self.pos_emb is not None:
            lengths = (~is_pad).sum(1, keepdim=True)
            recency = (lengths - 1 - torch.arange(items.shape[1], device=items.device)).clamp(0, self.pos_emb.num_embeddings - 1)
            x = x + self.pos_emb(recency)
        x = self.in_drop(x.masked_fill(is_pad.unsqueeze(-1), 0.0))
        return x, is_pad

    def encode(self, items: torch.Tensor, ratings: torch.Tensor, table: torch.Tensor):
        """Returns (user vector, encoded history tokens, padding mask)."""
        x, is_pad = self.history_inputs(items, ratings, table)
        if self.pooling == "attention":
            b = items.shape[0]
            x = torch.cat([self.user_tok.expand(b, -1, -1), x], dim=1)
            if self.cg_B is not None:
                Z = self.encoder(x, mask=self.cg_mask(items))
            else:
                mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=items.device), is_pad], dim=1)
                Z = self.encoder(x, src_key_padding_mask=mask)
            h, hist = Z[:, 0], Z[:, 1:]
        else:
            n = (~is_pad).sum(1, keepdim=True).clamp(min=1)
            h = x.sum(1) / n
            h = h + self.mlp(h)
            hist = x
        return self.out_norm(h), hist, is_pad

    def score_encoded(self, h: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        return h @ table.T + self.bias

    def cross_scores(self, hist: torch.Tensor, is_pad: torch.Tensor, table: torch.Tensor,
                     cand: torch.Tensor) -> torch.Tensor:
        """Target-aware term for per-user candidates (B x C): each candidate attends over the encoded history."""
        E = table[cand]
        A = torch.einsum("bcd,bld->bcl", self.cq(E) / math.sqrt(E.shape[-1]), self.ck(hist))
        A = A.masked_fill(is_pad.unsqueeze(1), float("-inf")).softmax(-1)
        return (A * torch.einsum("bld,bcd->bcl", self.cv(hist), E)).sum(-1)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor) -> torch.Tensor:
        """All-item scores; with cross, the dot score's top cross_k items also get the target-aware term."""
        table = self.item_table()
        h, hist, is_pad = self.encode(items, ratings, table)
        logits = self.score_encoded(h, table)
        if self.cross:
            seen = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, items.clamp(max=self.n_items - 1), True)
            top = logits.masked_fill(seen, float("-inf")).topk(self.cross_k, dim=1).indices
            logits = logits.scatter_add(1, top, self.cross_scores(hist, is_pad, table, top))
        return logits
