from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


def tensor_graph(matrix: sp.csr_matrix) -> torch.Tensor:
    matrix = matrix.astype(np.float32).tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr.astype(np.int64)),
                                  torch.from_numpy(matrix.indices.astype(np.int64)), torch.from_numpy(matrix.data),
                                  size=matrix.shape, check_invariants=True)


def item_graph(embedding: np.ndarray, count: int) -> sp.csr_matrix:
    norm = np.linalg.norm(embedding, axis=1)
    available = norm > 0.99
    vectors = embedding / np.maximum(norm[:, None], 1e-8)
    eligible = np.flatnonzero(available)
    if not len(eligible):
        return sp.eye(len(embedding), dtype=np.float32, format="csr")
    count = min(count, len(eligible))
    rows, columns = [], []
    for start in range(0, len(embedding), 256):
        stop = min(start + 256, len(embedding))
        scores = vectors[start:stop] @ vectors[eligible].T
        indices = np.argpartition(-scores, count - 1, axis=1)[:, :count]
        for offset in range(stop - start):
            user = start + offset
            chosen = eligible[indices[offset]] if available[user] else np.array([user])
            rows.extend([user] * len(chosen))
            columns.extend(chosen)
    adjacency = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, columns)), shape=(len(embedding), len(embedding)))
    degree = np.asarray(adjacency.sum(1)).ravel()
    scale = sp.diags(1 / np.sqrt(np.maximum(degree, 1)))
    return (scale @ adjacency @ scale).tocsr()


def degree_sample(matrix: sp.csr_matrix, rng: np.random.Generator, dropout: float) -> sp.csr_matrix:
    users = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    items = matrix.indices
    user_count = np.diff(matrix.indptr)
    item_count = np.asarray(matrix.sum(0)).ravel()
    weight = 1 / np.sqrt(user_count[users] * item_count[items])
    keep = max(1, int(matrix.nnz * (1 - dropout)))
    chosen = rng.choice(matrix.nnz, size=keep, replace=False, p=weight / weight.sum())
    return sp.csr_matrix((np.ones(keep, np.float32), (users[chosen], items[chosen])), shape=matrix.shape)


class Freedom(nn.Module):
    def __init__(self, n_users: int, text: np.ndarray, image: np.ndarray, graph: sp.csr_matrix, dimension: int = 64):
        super().__init__()
        self.n_users = n_users
        self.user = nn.Embedding(n_users, dimension)
        self.item = nn.Embedding(len(text), dimension)
        nn.init.xavier_uniform_(self.user.weight)
        nn.init.xavier_uniform_(self.item.weight)
        self.register_buffer("text_features", torch.from_numpy(text.astype(np.float32)))
        self.register_buffer("image_features", torch.from_numpy(image.astype(np.float32)))
        self.text_projection = nn.Linear(text.shape[1], dimension)
        self.image_projection = nn.Linear(image.shape[1], dimension)
        self.item_graph = tensor_graph(graph)

    def forward(self, unused_features: torch.Tensor, graph: torch.Tensor, layers: int) -> torch.Tensor:
        device = self.user.weight.device
        initial = torch.cat([self.user.weight, self.item.weight]).cpu()
        current, total = initial, initial
        for _ in range(layers):
            current = torch.sparse.mm(graph, current)
            total = total + current
        collaborative = (total / (layers + 1)).to(device)
        content = torch.sparse.mm(self.item_graph, self.item.weight.cpu()).to(device)
        return torch.cat([collaborative[:self.n_users], collaborative[self.n_users:] + content])

    def loss(self, vectors: torch.Tensor, users: torch.Tensor, positive: torch.Tensor,
             negative: torch.Tensor, auxiliary: float) -> torch.Tensor:
        left = vectors[users]
        difference = vectors[self.n_users + positive] - vectors[self.n_users + negative]
        result = F.softplus(-(left * difference).sum(1)).mean()
        for features, projection in ((self.text_features, self.text_projection), (self.image_features, self.image_projection)):
            if auxiliary:
                difference = projection(features[positive]) - projection(features[negative])
                result = result + auxiliary * F.softplus(-(left * difference).sum(1)).mean()
        return result
