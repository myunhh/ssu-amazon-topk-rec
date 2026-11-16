from contextlib import nullcontext

import numpy as np
import pytest
import torch
from torch import nn

from src.data import N_ITEMS
from src.gpu import inputs, token_cache
from src.gpu.train_ft import (
    SETTINGS,
    Tokens,
    embed,
    precision,
    refresh,
    select_rows,
    spliced,
    warmup_scale,
)

CPU = torch.device("cpu")
MISSING = [5, 17, 4000]


class TinyHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(6, 4)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.linear(tokens.mean(1))


def synthetic() -> tuple[TinyHead, Tokens, torch.Tensor]:
    torch.manual_seed(0)
    data = torch.randn(N_ITEMS, 3, 6)
    data[MISSING] = 0
    present = torch.ones(N_ITEMS)
    present[MISSING] = 0
    return TinyHead(), Tokens(data.half(), CPU), present


def test_gradients_flow_only_through_fresh_rows_and_missing_rows_stay_zero():
    head, tokens, present = synthetic()
    stale = refresh(head, tokens, present)
    assert not stale[MISSING].any()
    torch.testing.assert_close(stale[present.bool()].norm(dim=1), torch.ones(N_ITEMS - len(MISSING)))
    with torch.no_grad():
        head.linear.weight.add_(0.3 * torch.randn_like(head.linear.weight))
    rows = np.array([3, 5, 9, 17, 100, 2000])
    table, fresh = spliced(head, tokens, present, stale, rows)
    assert not table[MISSING].any() and not fresh[[1, 3]].any()
    kept = np.setdiff1d(np.arange(N_ITEMS), rows)
    assert torch.equal(table[kept], stale[kept])
    weights = torch.randn_like(table)
    (table * weights).sum().backward()
    through_table = head.linear.weight.grad.clone()
    head.zero_grad()
    (embed(head, tokens.take(rows), present[torch.from_numpy(rows)]) * weights[rows]).sum().backward()
    assert through_table.abs().sum() > 0
    torch.testing.assert_close(through_table, head.linear.weight.grad)
    assert not stale.requires_grad and table.requires_grad


def test_written_back_rows_match_a_full_refresh():
    head, tokens, present = synthetic()
    stale = refresh(head, tokens, present)
    rows = np.array([1, 5, 700, 19000])
    _, fresh = spliced(head, tokens, present, stale, rows)
    stale[torch.from_numpy(rows)] = fresh.detach()
    torch.testing.assert_close(stale, refresh(head, tokens, present), atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        head.linear.weight.add_(0.3 * torch.randn_like(head.linear.weight))
    _, fresh = spliced(head, tokens, present, stale, rows)
    stale[torch.from_numpy(rows)] = fresh.detach()
    full = refresh(head, tokens, present)
    torch.testing.assert_close(stale[torch.from_numpy(rows)], full[torch.from_numpy(rows)], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(stale, full)


@pytest.mark.parametrize("budget", [4, 12, 60, 1000])
def test_selected_rows_are_unique_within_budget_and_cover_targets(budget):
    rng = np.random.default_rng(budget)
    targets = [rng.choice(N_ITEMS, size, replace=False) for size in rng.integers(1, 8, 16)]
    items = np.full((16, 10), N_ITEMS)
    for row in range(16):
        items[row, :6] = rng.choice(N_ITEMS, 6, replace=False)
    rows = select_rows(targets, items, budget, rng)
    wanted = np.unique(np.concatenate(targets))
    assert len(rows) == len(np.unique(rows)) <= budget and np.array_equal(rows, np.sort(rows))
    assert rows.max() < N_ITEMS
    if len(wanted) <= budget:
        assert set(wanted) <= set(rows)
        assert set(rows) <= set(wanted) | set(np.unique(items))
        assert len(rows) == min(budget, len(set(wanted) | set(np.unique(items)) - {N_ITEMS}))
    else:
        assert len(rows) == budget and set(rows) <= set(wanted)


def test_warmup_is_linear_then_constant():
    warmup = SETTINGS["warmup"]
    scales = [warmup_scale(step) for step in range(warmup + 5)]
    assert scales[0] == 1 / warmup and scales[warmup - 1] == 1.0 and scales[warmup + 4] == 1.0
    np.testing.assert_allclose(np.diff(scales[:warmup]), 1 / warmup)
    assert warmup_scale(1, 4) == 0.5 and warmup_scale(10, 4) == 1.0


def test_real_split_reproduces_the_shipped_embeddings():
    pytest.importorskip("open_clip")
    needed = [inputs.MODEL / "open_clip_model.safetensors", inputs.IMAGES_MANIFEST, inputs.FASHION / "images/0.image", inputs.IMAGE]
    if not all(path.exists() for path in needed):
        pytest.skip("pinned snapshot or images not present")
    visual, preprocess = token_cache.load_model()
    frozen, module = token_cache.split(visual)
    assert all(p.requires_grad for p in module.parameters())
    assert not any(p.requires_grad for p in visual.parameters())
    records = token_cache.manifest_records(32)
    pixels = {record["item"]: token_cache.load_pixels(record, preprocess) for record in records[:16] if record["status"] == "ok"}
    ids = list(pixels)[:8]
    assert len(ids) == 8
    shipped = torch.from_numpy(np.load(inputs.IMAGE, mmap_mode="r")[ids].copy())
    with torch.no_grad():
        tokens = frozen(torch.stack([pixels[item] for item in ids]))
        encoded = torch.nn.functional.normalize(token_cache.head(module, tokens), dim=1)
    assert tokens.dtype == torch.float32 and tokens.shape == (8, visual.trunk.patch_embed.num_patches, visual.trunk.embed_dim)
    assert ((encoded * shipped).sum(1) > 0.9999).all()
    prefix = np.zeros((8, *tokens.shape[1:]), dtype=np.float16)
    for item in range(8):
        if item in pixels:
            prefix[item] = frozen(pixels[item].unsqueeze(0))[0].numpy()
    assert token_cache.verify_cache(prefix, module, CPU) > token_cache.MIN_COSINE
    with pytest.raises(ValueError):
        token_cache.verify_cache(prefix[::-1].copy(), module, CPU)


def test_exact_refresh_matches_the_default_path_on_cpu_and_keeps_missing_rows_zero():
    head, tokens, present = synthetic()
    default = refresh(head, tokens, present)
    exact = refresh(head, tokens, present, exact=True)
    assert torch.equal(default, exact)
    assert not default[MISSING].any() and not exact[MISSING].any()
    rows = torch.from_numpy(np.array([5, 9, 17]))
    assert not embed(head, tokens.take(rows.numpy()), present[rows], exact=True)[[0, 2]].any()
    assert isinstance(precision(CPU), nullcontext) and isinstance(precision(torch.device("cuda"), exact=True), nullcontext)
