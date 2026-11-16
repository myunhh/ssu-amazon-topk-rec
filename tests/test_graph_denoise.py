from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from src.alpha_model import normalized_graph
from src.graph_denoise import SemanticGraph, run, semantic_inputs, split_edges


def test_unaligned_final_budget_is_rejected_before_initializing_training():
    with pytest.raises(ValueError, match="graph-refresh boundary"):
        run(SimpleNamespace(refresh=10, steps=55, evaluate_every=50))


def test_removed_targets_do_not_enter_graph_or_user_semantic_inputs():
    matrix = sp.csr_matrix([[1, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    observed, users, items = split_edges(matrix, np.random.default_rng(0), 0.9)
    assert len(users) > 0
    assert np.asarray(observed[users, items]).sum() == 0
    assert (observed + sp.csr_matrix((np.ones(len(users)), (users, items)), shape=matrix.shape) != matrix).nnz == 0
    assert (np.diff(observed.indptr)[:2] >= 1).all()
    inputs = semantic_inputs(observed, np.eye(4, dtype=np.float32))
    np.testing.assert_array_equal(inputs[users, items], 0)
    np.testing.assert_array_equal(inputs[2], 0)


def test_semantic_and_id_parameters_receive_finite_gradients():
    matrix = sp.csr_matrix([[1, 1, 0], [0, 1, 1]], dtype=np.float32)
    item = np.eye(3, dtype=np.float32)
    model = SemanticGraph(3, 5, 4, 5, 0.1)
    result = model(torch.from_numpy(semantic_inputs(matrix, item)), normalized_graph(matrix), 2)
    (result * torch.arange(20).reshape(5, 4)).sum().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert torch.count_nonzero(model.ids.grad) > 0
