from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.data import Histories, split_random
from src.new_baselines.common import (
    frame_digest,
    popularity,
    rank_unseen,
    validate_frame,
    validate_users,
)
from src.new_baselines.sasrec import sample_negatives


@dataclass(frozen=True)
class OrderConfig:
    position: str = "rope"
    order_mode: str = "observed"
    hidden_dim: int = 64
    blocks: int = 2
    heads: int = 2
    dropout: float = 0.2
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 0.001
    seed: int = 0
    radius: int = 128
    own_items: int = 64
    neighbor_items: int = 64
    inner_fraction: float = 0.2
    inner_seed: int = 20261117
    shuffle_seed: int = 20261116

    def __post_init__(self) -> None:
        if self.position not in ("none", "learned", "rope") or self.order_mode not in ("observed", "shuffled"):
            raise ValueError("unknown position or order mode")
        if min(self.hidden_dim, self.blocks, self.heads, self.epochs, self.batch_size, self.own_items) < 1:
            raise ValueError("model dimensions, epochs, batch_size and own_items must be positive")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.position == "rope" and (self.hidden_dim // self.heads) % 2:
            raise ValueError("RoPE requires an even head dimension")
        if self.radius < 0 or self.neighbor_items < 0:
            raise ValueError("radius and neighbor_items must be nonnegative")
        if not 0 <= self.dropout < 1 or not 0 < self.inner_fraction < 1:
            raise ValueError("invalid dropout or inner_fraction")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")


@dataclass(frozen=True)
class ReviewKeys:
    keys: np.ndarray
    n_users: int
    n_items: int
    sha256: str

    @property
    def identity(self) -> dict:
        return {"sha256": self.sha256, "rows": len(self.keys), "n_users": self.n_users, "n_items": self.n_items}


def load_review_keys(path: Path, n_users: int, n_items: int) -> ReviewKeys:
    if n_users < 1 or n_items < 1:
        raise ValueError("catalog dimensions must be positive")
    digest = hashlib.sha256()
    keys = []
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"review row {number} must be an object")
            user, item = row.get("user_id"), row.get("item_id")
            if type(user) is not int or type(item) is not int or not 0 <= user < n_users or not 0 <= item < n_items:
                raise ValueError(f"review row {number} has invalid user/item IDs")
            keys.append(user * n_items + item)
    if not keys:
        raise ValueError("review sequence is empty")
    return ReviewKeys(np.asarray(keys, dtype=np.int64), n_users, n_items, digest.hexdigest())


def _arrays_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


@dataclass
class OrderContext:
    histories: Histories
    ranks: np.ndarray
    tokens: np.ndarray
    roles: np.ndarray
    positions: np.ndarray
    lengths: np.ndarray
    counts: np.ndarray
    provenance: dict

    @classmethod
    def from_frame(cls, observed: pd.DataFrame, reviews: ReviewKeys, config: OrderConfig) -> OrderContext:
        validate_frame(observed, reviews.n_users, reviews.n_items)
        observed_keys = np.sort(
            observed.user_id.to_numpy(dtype=np.int64) * reviews.n_items + observed.item_id.to_numpy(dtype=np.int64),
        )
        selected = reviews.keys[np.isin(reviews.keys, observed_keys)]
        if not np.array_equal(np.sort(selected), observed_keys):
            raise ValueError("observed pairs are missing or duplicated in reviews")
        users, first = np.unique(selected // reviews.n_items, return_index=True)
        ordered = users[np.argsort(first, kind="stable")]
        if config.order_mode == "shuffled":
            ordered = np.asarray(sorted(users.tolist(), key=lambda user: (
                hashlib.sha256(f"{config.shuffle_seed}:{user}".encode()).digest(), user,
            )), dtype=np.int64)
        ranks = np.full(reviews.n_users, -1, dtype=np.int64)
        ranks[ordered] = np.arange(len(ordered), dtype=np.int64)
        histories = Histories.from_df(observed, reviews.n_users)
        width = config.own_items + config.neighbor_items
        tokens = np.zeros((reviews.n_users, width), dtype=np.int64)
        roles = np.zeros_like(tokens)
        positions = np.zeros_like(tokens)
        lengths = np.zeros(reviews.n_users, dtype=np.int64)
        for user in ordered:
            own = histories.items[user][-config.own_items:]
            cursor = len(own)
            tokens[user, :cursor] = own + 1
            roles[user, :cursor] = 1
            rank = int(ranks[user])
            nearby = sorted(
                (index for index in range(max(0, rank - config.radius), min(len(ordered), rank + config.radius + 1))
                 if index != rank),
                key=lambda index: (abs(index - rank), index),
            ) if config.neighbor_items else []
            neighbors = [(histories.items[ordered[index]][::-1], index - rank) for index in nearby]
            limit = cursor + config.neighbor_items
            for depth in range(max((len(items) for items, _ in neighbors), default=0)):
                for items, distance in neighbors:
                    if depth < len(items):
                        tokens[user, cursor] = items[depth] + 1
                        roles[user, cursor] = 2
                        positions[user, cursor] = distance
                        cursor += 1
                        if cursor == limit:
                            break
                if cursor == limit:
                    break
            lengths[user] = cursor
        provenance = {
            "observed_sha256": frame_digest(observed),
            "observed_rows": len(observed),
            "ranked_users": len(ordered),
            "order_mode": config.order_mode,
            "ranks_sha256": _arrays_digest(ranks),
            "context_sha256": _arrays_digest(tokens, roles, positions),
            "position_axis": "first user appearance after filtering reviews to observed interactions",
        }
        return cls(histories, ranks, tokens, roles, positions, lengths, popularity(histories, reviews.n_items), provenance)

    def batch(self, users: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        width = max(1, int(self.lengths[users].max()))
        return tuple(torch.from_numpy(array[users, :width]).to(device) for array in (self.tokens, self.roles, self.positions))


def rotate_pairs(values: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    even, odd = values[..., 0::2], values[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


class OrderAttentionBlock(nn.Module):
    def __init__(self, config: OrderConfig):
        super().__init__()
        self.heads, self.dropout = config.heads, config.dropout
        self.attention_norm = nn.LayerNorm(config.hidden_dim)
        self.qkv = nn.Linear(config.hidden_dim, 3 * config.hidden_dim)
        self.output = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.feedforward_norm = nn.LayerNorm(config.hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(config.hidden_dim, 4 * config.hidden_dim), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(4 * config.hidden_dim, config.hidden_dim), nn.Dropout(config.dropout),
        )

    def forward(
        self, inputs: torch.Tensor, valid: torch.Tensor,
        rotation: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        batch, length, dim = inputs.shape
        qkv = self.qkv(self.attention_norm(inputs)).view(batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if rotation is not None:
            cosine, sine = rotation
            q, k = rotate_pairs(q, cosine, sine), rotate_pairs(k, cosine, sine)
        attention = F.scaled_dot_product_attention(
            q, k, v, attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        hidden = inputs + F.dropout(
            self.output(attention.transpose(1, 2).reshape(batch, length, dim)), self.dropout, self.training,
        )
        return (hidden + self.feedforward(self.feedforward_norm(hidden))) * valid[..., None]


class OrderRec(nn.Module):
    def __init__(self, n_items: int, config: OrderConfig):
        super().__init__()
        if n_items < 1:
            raise ValueError("n_items must be positive")
        self.n_items, self.config = n_items, config
        self.items = nn.Embedding(n_items + 1, config.hidden_dim, padding_idx=0)
        self.roles = nn.Embedding(3, config.hidden_dim, padding_idx=0)
        self.query = nn.Parameter(torch.empty(1, 1, config.hidden_dim))
        self.blocks = nn.ModuleList(OrderAttentionBlock(config) for _ in range(config.blocks))
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.normal_(self.items.weight, std=0.02)
        nn.init.normal_(self.roles.weight, std=0.02)
        nn.init.normal_(self.query, std=0.02)
        with torch.no_grad():
            self.items.weight[0].zero_()
            self.roles.weight[0].zero_()
        # Create mode-specific parameters last so shared initialization stays paired.
        self.positions = nn.Embedding(2 * config.radius + 1, config.hidden_dim) if config.position == "learned" else None
        if self.positions is not None:
            nn.init.normal_(self.positions.weight, std=0.02)
        head_dim = config.hidden_dim // config.heads
        self.register_buffer("frequencies", 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim), persistent=False)

    def forward(self, tokens: torch.Tensor, roles: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or roles.shape != tokens.shape or positions.shape != tokens.shape:
            raise ValueError("tokens, roles and positions must have matching [batch, length] shapes")
        valid = torch.cat((torch.ones_like(tokens[:, :1], dtype=torch.bool), tokens != 0), dim=1)
        coordinates = torch.cat((torch.zeros_like(positions[:, :1]), positions), dim=1)
        hidden = self.items(tokens) * math.sqrt(self.config.hidden_dim) + self.roles(roles)
        hidden = torch.cat((self.query.expand(len(tokens), -1, -1), hidden), dim=1)
        if self.positions is not None:
            hidden = hidden + self.positions(coordinates + self.config.radius)
        hidden = self.dropout(hidden) * valid[..., None]
        rotation = None
        if self.config.position == "rope":
            angles = coordinates[:, None, :, None].float() * self.frequencies
            rotation = (angles.cos().to(hidden.dtype), angles.sin().to(hidden.dtype))
        for block in self.blocks:
            hidden = block(hidden, valid, rotation)
        return self.final_norm(hidden[:, 0])

    def loss(
        self, tokens: torch.Tensor, roles: torch.Tensor, positions: torch.Tensor,
        positive: torch.Tensor, negative: torch.Tensor,
    ) -> torch.Tensor:
        valid = positive != 0
        if not bool(valid.any()):
            raise ValueError("training batch has no supervision targets")
        owners = valid.nonzero(as_tuple=True)[0]
        features = self(tokens, roles, positions)[owners]
        positive_logits = (features * self.items(positive[valid])).sum(-1)
        negative_logits = (features * self.items(negative[valid])).sum(-1)
        return (F.softplus(-positive_logits) + F.softplus(negative_logits)).mean()

    def score(self, context: OrderContext, users: np.ndarray) -> np.ndarray:
        validate_users(users, len(context.histories.items))
        self.eval()
        with torch.inference_mode():
            features = self(*context.batch(users, self.items.weight.device))
            scores = (features @ self.items.weight[1:].T).cpu().numpy()
        cold = context.lengths[users] == 0
        if cold.any():
            scores[cold] = context.counts
        return scores

    def recommend(self, context: OrderContext, users: np.ndarray, k: int) -> np.ndarray:
        validate_users(users, len(context.histories.items))
        output = np.empty((len(users), k), dtype=np.int64)
        for start in range(0, len(users), self.config.batch_size):
            batch = users[start : start + self.config.batch_size]
            for offset, (user, scores) in enumerate(zip(batch, self.score(context, batch), strict=True)):
                output[start + offset] = rank_unseen(scores, context.histories.items[user], k)
        return output

    def save(self, path: Path) -> None:
        torch.save({
            "n_items": self.n_items,
            "config": asdict(self.config),
            "state_dict": {name: value.detach().cpu() for name, value in self.state_dict().items()},
        }, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> OrderRec:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(checkpoint["n_items"], OrderConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return model.to(device).eval()


def fit_order_rec(
    observed: pd.DataFrame, reviews: ReviewKeys, n_users: int, n_items: int,
    config: OrderConfig, device: str = "cpu",
) -> tuple[OrderRec, dict]:
    if (n_users, n_items) != (reviews.n_users, reviews.n_items):
        raise ValueError("review catalog differs from training catalog")
    validate_frame(observed, n_users, n_items)
    inner_observed, supervision = split_random(observed, config.inner_fraction, config.inner_seed)
    if inner_observed.empty:
        raise ValueError("ordering model needs observed context after the supervision split")
    context = OrderContext.from_frame(inner_observed, reviews, config)
    full_histories = Histories.from_df(observed, n_users)
    targets = Histories.from_df(supervision, n_users).items
    users = np.asarray([
        user for user in range(n_users)
        if len(targets[user]) and len(context.histories.items[user]) and len(full_histories.items[user]) < n_items
    ], dtype=np.int64)
    if not len(users):
        raise ValueError("ordering model needs observed context, an inner target and an unseen negative")
    positive = np.zeros((len(users), max(len(targets[user]) for user in users)), dtype=np.int64)
    for row, user in enumerate(users):
        positive[row, :len(targets[user])] = targets[user] + 1
    torch.manual_seed(config.seed)
    model = OrderRec(n_items, config).to(device)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98))
    log = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(users))
        total_loss, total_targets = 0.0, 0
        for start in range(0, len(users), config.batch_size):
            ids = order[start : start + config.batch_size]
            batch_users = users[ids]
            pos = positive[ids]
            neg = sample_negatives(full_histories, batch_users, pos, n_items, rng)
            batch = context.batch(batch_users, model.items.weight.device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(*batch, torch.from_numpy(pos).to(device), torch.from_numpy(neg).to(device))
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite ordering training loss")
            loss.backward()
            optimizer.step()
            count = int(np.count_nonzero(pos))
            total_loss += float(loss.detach()) * count
            total_targets += count
        record = {"epoch": epoch, "training_loss": total_loss / total_targets, "targets": total_targets}
        log.append(record)
        print(json.dumps(record), flush=True)
    return model.eval(), {
        "config": asdict(config),
        "epochs": log,
        "training_context": context.provenance,
        "supervision_sha256": frame_digest(supervision),
        "supervision_rows": len(supervision),
        "training_users": len(users),
        "negative_exclusion": "all externally observed interactions, including inner supervision targets",
    }
