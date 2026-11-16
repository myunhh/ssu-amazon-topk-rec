from pathlib import Path
from typing import TypedDict, assert_never

import numpy as np
import pytest
import torch

from src.data import N_ITEMS, Histories
from src.models.attention_rec import HistoryAttentionRec
from src.models.latent_cross import Architecture, LatentCrossConfig, LatentCrossRec
from src.train import build_model, load_checkpoint, masked_batch, train_step


class ModelOptions(TypedDict, total=False):
    arch: str
    num_latents: int
    d: int
    layers: int
    heads: int
    dropout: float
    pooling: str
    meta: str
    use_rating: bool
    max_len: int
    mask_ratio: float
    cross: bool
    cg_bias: str
    pos: str


@pytest.fixture(autouse=True)
def deterministic_torch() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)


@pytest.mark.parametrize("depth", [2, 4])
def test_scores_ignore_padding_and_history_order(depth: int) -> None:
    model = LatentCrossRec(LatentCrossConfig(n_items=32, d=16, layers=depth)).eval()
    items = torch.tensor([[1, 2, 3], [7, 8, 9]])
    ratings = torch.tensor([[5, 4, 3], [1, 2, 5]])
    order = torch.tensor([2, 0, 1])

    expected = model(items, ratings)
    reordered = model(items[:, order], ratings[:, order])
    padded = model(torch.cat([items, torch.full((2, 2), 32)], dim=1),
                   torch.cat([ratings, torch.full((2, 2), 5)], dim=1))

    torch.testing.assert_close(reordered, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(padded, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("depth", [2, 4])
def test_every_self_cross_and_ffn_block_learns_from_recommendation_loss(depth: int) -> None:
    model = LatentCrossRec(LatentCrossConfig(n_items=32, d=16, layers=depth))

    scores = model(torch.tensor([[1, 2, 32], [7, 8, 9]]), torch.tensor([[5, 4, 0], [2, 3, 5]]))
    torch.nn.functional.cross_entropy(scores, torch.tensor([4, 11])).backward()

    parameters = {"latents": model.latents}
    for index, block in enumerate(model.blocks):
        parameters.update({
            f"self_{index}": block.self_attn.in_proj_weight,
            f"cross_{index}": block.multihead_attn.in_proj_weight,
            f"ffn_{index}": block.linear1.weight,
        })
    for name, parameter in parameters.items():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum().item() > 0, name


@pytest.fixture
def config() -> ModelOptions:
    return {
        "arch": "latent-cross", "num_latents": 8, "d": 16, "layers": 2, "heads": 4,
        "dropout": 0.0, "pooling": "attention", "meta": "none", "use_rating": True,
        "max_len": 3, "mask_ratio": 0.4,
    }


@pytest.mark.parametrize("architecture", [Architecture.LATENT_CROSS, Architecture.ATTENTION])
def test_checkpoint_roundtrip_preserves_scores_including_legacy_config(
    tmp_path: Path, config: ModelOptions, architecture: Architecture,
) -> None:
    cfg = config.copy()
    match architecture:
        case Architecture.ATTENTION:
            del cfg["arch"]
            del cfg["num_latents"]
            model = HistoryAttentionRec(N_ITEMS, d=16, dropout=0.0).eval()
        case Architecture.LATENT_CROSS:
            model = LatentCrossRec(LatentCrossConfig(n_items=N_ITEMS, d=16, dropout=0.0)).eval()
        case unreachable:
            assert_never(unreachable)
    inputs = torch.tensor([[3, 5, N_ITEMS], [1, 2, 3]])
    ratings = torch.tensor([[5, 4, 0], [1, 2, 5]])
    expected = model(inputs, ratings)
    checkpoint = tmp_path / "model.pt"
    torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": 1}, checkpoint)

    loaded, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    actual = loaded(inputs, ratings)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_training_loss_uses_inference_scores_without_hidden_targets_in_memory(config: ModelOptions) -> None:
    hist = Histories(
        [np.array([1, 2, 3, 4, 5]), np.array([6, 7, 8, 9, 10])],
        [np.array([5, 4, 3, 2, 1]), np.array([1, 2, 3, 4, 5])],
        [np.arange(5), np.arange(5)],
    )
    users = np.arange(2)
    items, ratings, targets = masked_batch(hist, users, np.random.default_rng(9), 3, 0.4)
    for row, target in zip(items, targets, strict=True):
        assert set(row).isdisjoint(target)
    model = build_model(config).eval()
    logits = model(torch.from_numpy(items), torch.from_numpy(ratings))
    expected_rows = []
    for row, shown, target in zip(logits, items, targets, strict=True):
        excluded = torch.zeros(N_ITEMS, dtype=torch.bool)
        excluded[shown[shown != N_ITEMS]] = True
        log_probs = torch.log_softmax(row.masked_fill(excluded, -torch.inf), dim=0)
        expected_rows.append(-log_probs[target].mean())
    expected_loss = torch.stack(expected_rows).mean().item()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)

    actual_loss = train_step(model, optimizer, hist, users, np.random.default_rng(9), config, torch.device("cpu"))

    assert actual_loss == pytest.approx(expected_loss, abs=1e-6)


@pytest.mark.parametrize("override", [
    {"cross": True}, {"cg_bias": "matrix.npy"}, {"pos": "recency"},
    {"pooling": "mean"}, {"num_latents": 0}, {"layers": 0}, {"d": 17},
])
def test_invalid_latent_options_fail_before_training(config: ModelOptions, override: ModelOptions) -> None:
    with pytest.raises(ValueError, match="latent-cross"):
        build_model(config | override)
