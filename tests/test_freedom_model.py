import numpy as np
import scipy.sparse as sp
import torch

from src.alpha_model import normalized_graph
from src.freedom_model import Freedom, degree_sample, item_graph


def test_item_graph_keeps_missing_modality_as_identity_and_normalizes_known_neighbors():
    vectors = np.array([[1, 0], [0.8, 0.6], [0, 0]], dtype=np.float32)
    graph = item_graph(vectors, 2).toarray()
    np.testing.assert_allclose(graph, [[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]], atol=1e-7)


def test_degree_sampling_is_observed_only_and_freedom_loss_backpropagates():
    matrix = sp.csr_matrix([[1, 1, 0], [0, 1, 1]], dtype=np.float32)
    sampled = degree_sample(matrix, np.random.default_rng(0), 0.5)
    assert sampled.nnz == 2
    assert sampled.multiply(matrix).nnz == sampled.nnz
    features = np.eye(3, dtype=np.float32)
    model = Freedom(2, features, features, item_graph(features, 1), dimension=4)
    vectors = model(torch.empty(0), normalized_graph(matrix), 2)
    loss = model.loss(vectors, torch.tensor([0, 1]), torch.tensor([0, 2]), torch.tensor([2, 0]), 1e-4)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
