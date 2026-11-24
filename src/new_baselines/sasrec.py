from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data import Histories
from src.new_baselines.common import popularity, rank_unseen


@dataclass(frozen=True)
class SASRecConfig:
    hidden_dim: int = 64
    blocks: int = 2
    heads: int = 2
    maxlen: int = 50
    dropout: float = 0.2
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 0.001
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.hidden_dim, self.blocks, self.heads, self.maxlen, self.epochs, self.batch_size) < 1:
            raise ValueError("SASRec dimensions, epochs and batch_size must be positive")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if not 0 <= self.dropout < 1 or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("invalid dropout or learning_rate")


class AttentionBlock(nn.Module):
    def __init__(self, config: SASRecConfig):
        super().__init__()
        self.heads, self.dropout = config.heads, config.dropout
        self.attention_norm = nn.LayerNorm(config.hidden_dim, eps=1e-8)
        self.query = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.key = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.value = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.feedforward_norm = nn.LayerNorm(config.hidden_dim, eps=1e-8)
        self.feedforward = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor, allowed: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, length, dim = inputs.shape
        queries = self.attention_norm(inputs)
        q = self.query(queries).view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
        k = self.key(inputs).view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
        v = self.value(inputs).view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
        attention = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed[:, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        hidden = queries + attention.transpose(1, 2).reshape(batch, length, dim)
        normalized = self.feedforward_norm(hidden)
        return (normalized + self.feedforward(normalized)) * valid[..., None]


class SASRec(nn.Module):
    def __init__(self, n_items: int, config: SASRecConfig):
        super().__init__()
        if n_items < 1:
            raise ValueError("n_items must be positive")
        self.n_items, self.config = n_items, config
        self.items = nn.Embedding(n_items + 1, config.hidden_dim, padding_idx=0)
        self.positions = nn.Embedding(config.maxlen, config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(AttentionBlock(config) for _ in range(config.blocks))
        self.final_norm = nn.LayerNorm(config.hidden_dim, eps=1e-8)
        nn.init.normal_(self.items.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)
        with torch.no_grad():
            self.items.weight[0].zero_()
        self.register_buffer("causal", torch.ones(config.maxlen, config.maxlen, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer("diagonal", torch.eye(config.maxlen, dtype=torch.bool), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= self.config.maxlen:
            raise ValueError("sequence must be [batch, length] with length <= maxlen")
        length = tokens.shape[1]
        valid = tokens != 0
        allowed = self.causal[:length, :length][None] & valid[:, None, :]
        # Padding queries get one inert key instead of an all-masked softmax row.
        allowed = allowed | (~valid[:, :, None] & self.diagonal[:length, :length][None])
        hidden = self.items(tokens) * math.sqrt(self.config.hidden_dim)
        hidden = self.dropout(hidden + self.positions(torch.arange(length, device=tokens.device)))
        hidden = hidden * valid[..., None]
        for block in self.blocks:
            hidden = block(hidden, allowed, valid)
        return self.final_norm(hidden) * valid[..., None]

    def loss(self, tokens: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        valid = positive != 0
        if not bool(valid.any()):
            raise ValueError("training batch has no next-item targets")
        features = self(tokens)[valid]
        positive_logits = (features * self.items(positive[valid])).sum(dim=-1)
        negative_logits = (features * self.items(negative[valid])).sum(dim=-1)
        return (F.softplus(-positive_logits) + F.softplus(negative_logits)).mean()

    def score(self, histories: Histories, users: np.ndarray) -> np.ndarray:
        device = self.items.weight.device
        tokens = sequence_batch(histories, users, self.config.maxlen)
        self.eval()
        with torch.inference_mode():
            hidden = self(torch.from_numpy(tokens).to(device))[:, -1]
            scores = (hidden @ self.items.weight[1:].T).cpu().numpy()
        cold = np.array([len(histories.items[user]) == 0 for user in users])
        if cold.any():
            scores[cold] = popularity(histories, self.n_items)
        return scores

    def recommend(self, histories: Histories, users: np.ndarray, k: int) -> np.ndarray:
        output = np.empty((len(users), k), dtype=np.int64)
        for start in range(0, len(users), self.config.batch_size):
            batch = users[start : start + self.config.batch_size]
            for offset, (user, scores) in enumerate(zip(batch, self.score(histories, batch), strict=True)):
                output[start + offset] = rank_unseen(scores, histories.items[user], k)
        return output

    def save(self, path: Path) -> None:
        torch.save({
            "n_items": self.n_items,
            "config": asdict(self.config),
            "state_dict": {name: tensor.detach().cpu() for name, tensor in self.state_dict().items()},
        }, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> SASRec:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(checkpoint["n_items"], SASRecConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return model.to(device).eval()


def sequence_batch(histories: Histories, users: np.ndarray, maxlen: int) -> np.ndarray:
    tokens = np.zeros((len(users), maxlen), dtype=np.int64)
    for row, user in enumerate(users):
        items = histories.items[user][-maxlen:]
        if len(items):
            tokens[row, -len(items):] = items + 1
    return tokens


def training_arrays(histories: Histories, n_items: int, maxlen: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = np.array([
        user for user, items in enumerate(histories.items)
        if len(items) > 1 and len(np.unique(items)) < n_items
    ], dtype=np.int64)
    if not len(users):
        raise ValueError("SASRec needs a user with two observed items and an unseen negative")
    tokens = np.zeros((len(users), maxlen), dtype=np.int64)
    positive = np.zeros_like(tokens)
    for row, user in enumerate(users):
        sequence = histories.items[user][-(maxlen + 1):] + 1
        length = len(sequence) - 1
        tokens[row, -length:] = sequence[:-1]
        positive[row, -length:] = sequence[1:]
    return users, tokens, positive


def sample_negatives(
    histories: Histories, users: np.ndarray, positive: np.ndarray,
    n_items: int, rng: np.random.Generator,
) -> np.ndarray:
    negative = np.zeros_like(positive)
    for row, user in enumerate(users):
        observed = np.unique(histories.items[user])
        remaining = n_items - len(observed)
        if remaining < 1:
            raise ValueError("no unseen negative available")
        mask = positive[row] != 0
        samples = rng.integers(remaining, size=int(mask.sum()))
        # Map uniform ranks in the complement without rejection sampling.
        gaps = observed - np.arange(len(observed))
        negative[row, mask] = samples + np.searchsorted(gaps, samples, side="right") + 1
    return negative


def fit_sasrec(
    histories: Histories, n_items: int, config: SASRecConfig, device: str = "cpu",
) -> tuple[SASRec, list[dict]]:
    users, tokens, positive = training_arrays(histories, n_items, config.maxlen)
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    model = SASRec(n_items, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98))
    log = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(users))
        loss_sum, targets = 0.0, 0
        for start in range(0, len(users), config.batch_size):
            ids = order[start : start + config.batch_size]
            pos = positive[ids]
            neg = sample_negatives(histories, users[ids], pos, n_items, rng)
            inputs = [torch.from_numpy(array).to(device) for array in (tokens[ids], pos, neg)]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(*inputs)
            if not torch.isfinite(loss):
                raise ValueError("non-finite SASRec training loss")
            loss.backward()
            optimizer.step()
            count = int(np.count_nonzero(pos))
            loss_sum += loss.item() * count
            targets += count
        record = {"epoch": epoch, "training_loss": loss_sum / targets, "targets": targets}
        log.append(record)
        print(json.dumps(record), flush=True)
    return model.eval(), log
