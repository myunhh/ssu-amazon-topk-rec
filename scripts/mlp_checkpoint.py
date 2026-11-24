"""Inference checkpoints for the normal-score rerankers, including their fitted preprocessing."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path: Path, body: torch.nn.Module, edges: torch.Tensor, feature_names: list[str],
                    parameters: dict, config: dict, family: str, vectors: torch.nn.Embedding | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        "schema_version": 1, "family": family, "config": config, "parameters": parameters,
        "feature_names": list(feature_names), "torch_version": str(torch.__version__),
        "edges": edges.detach().cpu(),
        "state_dict": {name: value.detach().cpu() for name, value in body.state_dict().items()},
        "item_vectors": None if vectors is None else vectors.weight.detach().cpu(),
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".partial") as temporary:
        torch.save(saved, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)


def predict_checkpoint(path: Path, frame, device: str = "cuda") -> np.ndarray:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema_version"] != 1:
        raise ValueError("unsupported MLP checkpoint schema")
    if saved["feature_names"] != list(frame.names):
        raise ValueError("MLP checkpoint feature names or order differ from the frame")
    edges = saved["edges"].to(device)
    if tuple(edges.shape) != (len(frame.names), 255):
        raise ValueError("MLP checkpoint quantile dimensions differ from the frame")
    params = saved["parameters"]
    embedding = saved["item_vectors"]
    vectors = None if embedding is None else torch.nn.Embedding.from_pretrained(embedding).to(device)
    width = len(frame.names) + (0 if embedding is None else embedding.shape[1])
    layers = []
    for hidden in params["hidden"]:
        layers.extend([torch.nn.Linear(width, hidden), torch.nn.SiLU(), torch.nn.Dropout(params["dropout"])])
        width = hidden
    body = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1)).to(device)
    body.load_state_dict(saved["state_dict"], strict=True)
    body.eval()
    item = None if vectors is None else torch.from_numpy(np.asarray(frame.item).astype(np.int64)).to(device)
    result = np.empty(len(frame), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(frame), 250000):
            rows = slice(start, min(start + 250000, len(frame)))
            raw = torch.from_numpy(np.ascontiguousarray(frame.values(rows, None, True).T)).to(device)
            share = (torch.searchsorted(edges, raw).float() + .5) / 256
            features = torch.where(torch.isnan(raw), 0., 2**.5 * torch.erfinv(2 * share - 1)).T.contiguous()
            if vectors is not None:
                features = torch.cat([features, vectors(item[rows])], dim=1)
            result[rows] = torch.sigmoid(body(features).squeeze(1)).cpu().numpy()
    return result
