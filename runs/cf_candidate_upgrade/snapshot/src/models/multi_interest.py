"""Multi-interest readout (ComiRec-style) on top of HistoryAttentionRec.

The base model scores items with one user vector: s_ui = h_u . e_i + b_i.  Here the user gets K interest
vectors h_u1..h_uK and an item is scored by a soft maximum over its K affinities

    s_ui = tau * logsumexp_k((h_uk . e_i) / tau) + b_i

tau -> 0 is a hard max (item matched to its best interest), tau -> inf is the mean affinity plus the
constant tau*log K (which cancels in the softmax), i.e. the single-vector model.  tau is learnable
(stored as log tau) unless ``learn_tau=False``.

Readouts:
  tokens  K learned [INT_k] tokens replace the single [USER] token inside the bidirectional encoder;
          interest k is the k-th output token (shared LayerNorm).
  cross   the base encoder runs unchanged ([USER] + history); K learned queries cross-attend over the
          encoded tokens and interest k = LN(h_user + attn_k), i.e. a global vector plus a taste offset.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.models.attention_rec import HistoryAttentionRec


class MultiInterestRec(HistoryAttentionRec):
    def __init__(self, n_items: int, *, num_interests: int = 4, readout: str = "tokens", tau: float = 0.5,
                 learn_tau: bool = True, d: int = 128, n_heads: int = 4, dropout: float = 0.2, **kw) -> None:
        super().__init__(n_items, d=d, n_heads=n_heads, dropout=dropout, pooling="attention", **kw)
        if num_interests < 1 or readout not in ("tokens", "cross") or tau <= 0:
            raise ValueError(f"bad multi-interest config K={num_interests} readout={readout} tau={tau}")
        self.K, self.readout = num_interests, readout
        log_tau = torch.tensor(math.log(tau))
        if learn_tau:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer("log_tau", log_tau)
        if readout == "tokens":
            del self.user_tok
            self.int_tok = nn.Parameter(torch.randn(1, num_interests, d) * 0.02)
        else:
            self.int_query = nn.Parameter(torch.randn(1, num_interests, d) * 0.02)
            self.q_norm, self.kv_norm = nn.LayerNorm(d), nn.LayerNorm(d)
            self.int_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp()

    def encode(self, items: torch.Tensor, ratings: torch.Tensor, table: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (interest vectors B x K x d, encoded history tokens, padding mask)."""
        x, is_pad = self.history_inputs(items, ratings, table)
        b = items.shape[0]
        if self.readout == "tokens":
            x = torch.cat([self.int_tok.expand(b, -1, -1), x], dim=1)
            head = torch.zeros(b, self.K, dtype=torch.bool, device=items.device)
            Z = self.encoder(x, src_key_padding_mask=torch.cat([head, is_pad], dim=1))
            return self.out_norm(Z[:, : self.K]), Z[:, self.K :], is_pad
        x = torch.cat([self.user_tok.expand(b, -1, -1), x], dim=1)
        mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=items.device), is_pad], dim=1)
        Z = self.encoder(x, src_key_padding_mask=mask)
        kv = self.kv_norm(Z)
        a, _ = self.int_attn(self.q_norm(self.int_query.expand(b, -1, -1)), kv, kv,
                             key_padding_mask=mask, need_weights=False)
        return self.out_norm(Z[:, :1] + a), Z[:, 1:], is_pad

    def affinities(self, h: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """B x K x N raw interest-item dot products."""
        return torch.einsum("bkd,nd->bkn", h, table)

    def score_encoded(self, h: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        tau = self.tau
        return tau * torch.logsumexp(self.affinities(h, table) / tau, dim=1) + self.bias
