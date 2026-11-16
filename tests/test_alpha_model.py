import numpy as np
import scipy.sparse as sp
import torch

from src.alpha_model import normalized_graph, propagate, sampled_loss


def test_symmetric_graph_propagation_matches_dense_reference_and_backpropagates():
    matrix = sp.csr_matrix([[1, 1], [0, 1]], dtype=np.float32)
    graph = normalized_graph(matrix)
    initial = torch.tensor([[1., 2.], [3., -1.], [2., 1.], [-1., 4.]], requires_grad=True)
    dense = graph.to_dense()
    expected = torch.nn.functional.normalize((initial + dense @ initial + dense @ dense @ initial) / 3, dim=1)
    actual = propagate(initial, graph, 2)
    torch.testing.assert_close(actual, expected)
    actual.square().mul(torch.arange(8).reshape(4, 2)).sum().backward()
    assert torch.isfinite(initial.grad).all()
    assert torch.count_nonzero(initial.grad) > 0


def test_sampled_loss_excludes_observed_negative_pool_items():
    vectors = torch.tensor([[1., 0.], [1., 0.], [-1., 0.]], requires_grad=True)
    loss = sampled_loss(vectors, torch.tensor([0]), torch.tensor([0]), torch.tensor([0, 1]),
                        torch.tensor([[True, False]]), 1, 1.0)
    torch.testing.assert_close(loss, torch.log1p(torch.exp(torch.tensor(-2.))))
    loss.backward()
    assert torch.isfinite(vectors.grad).all()
