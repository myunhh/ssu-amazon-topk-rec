from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


def normalized_graph(matrix: sp.csr_matrix) -> torch.Tensor:
    graph = sp.bmat([[None, matrix], [matrix.T, None]], format="csr", dtype=np.float32)
    degree = np.asarray(graph.sum(1)).ravel()
    scale = sp.diags(1 / np.sqrt(np.maximum(degree, 1)))
    graph = (scale @ graph @ scale).tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(graph.indptr.astype(np.int64)),
                                   torch.from_numpy(graph.indices.astype(np.int64)),
                                   torch.from_numpy(graph.data), size=graph.shape, check_invariants=True)


def propagate(projected: torch.Tensor, graph: torch.Tensor, layers: int) -> torch.Tensor:
    current = projected.cpu()
    total = current
    for _ in range(layers):
        current = torch.sparse.mm(graph, current)
        total = total + current
    return F.normalize((total / (layers + 1)).to(projected.device), dim=1)


class LanguageProjection(nn.Module):
    def __init__(self, input_dim: int, dimension: int, hidden: int):
        super().__init__()
        self.projector = (nn.Sequential(nn.Linear(input_dim, hidden), nn.LeakyReLU(), nn.Linear(hidden, dimension))
                          if hidden else nn.Sequential(nn.Linear(input_dim, dimension, bias=False)))

    def forward(self, features: torch.Tensor, graph: torch.Tensor, layers: int) -> torch.Tensor:
        return propagate(self.projector(features), graph, layers)


def sampled_loss(embeddings: torch.Tensor, users: torch.Tensor, positive: torch.Tensor,
                 negatives: torch.Tensor, invalid_negative: torch.Tensor, n_users: int,
                 temperature: float) -> torch.Tensor:
    left = embeddings[users]
    pos = (left * embeddings[n_users + positive]).sum(1, keepdim=True)
    neg = left @ embeddings[n_users + negatives].T
    neg = neg.masked_fill(invalid_negative, -torch.inf)
    logits = torch.cat([pos, neg], dim=1) / temperature
    target = torch.zeros(len(users), dtype=torch.long, device=embeddings.device)
    return F.cross_entropy(logits, target)
