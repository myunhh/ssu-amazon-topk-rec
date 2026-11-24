from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from src.alpha_model import (
    LanguageProjection,
    normalized_graph,
    propagate,
    sampled_loss,
)
from src.alpha_trial import EMBEDDING, evaluate
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir

OUT = Path("runs/leaderboard_push_20261114/graph_denoise")


def split_edges(matrix: sp.csr_matrix, rng: np.random.Generator, fraction: float) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    if not 0 < fraction < 1:
        raise ValueError("mask fraction must be between zero and one")
    users = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    items = matrix.indices
    keep = rng.random(matrix.nnz) >= fraction
    counts = np.diff(matrix.indptr)
    active = np.flatnonzero(counts)
    preserve = matrix.indptr[active] + (rng.random(len(active)) * counts[active]).astype(np.int64)
    keep[preserve] = True
    observed = sp.csr_matrix((np.ones(int(keep.sum()), np.float32), (users[keep], items[keep])), shape=matrix.shape)
    return observed, users[~keep], items[~keep]


def semantic_inputs(matrix: sp.csr_matrix, item: np.ndarray) -> np.ndarray:
    degree = np.asarray(matrix.sum(1))
    user = (matrix @ item) / np.maximum(degree, 1)
    return np.concatenate([user, item]).astype(np.float32)


class SemanticGraph(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dimension: int, nodes: int, id_scale: float):
        super().__init__()
        self.projector = LanguageProjection(input_dim, dimension, hidden).projector
        self.id_scale = id_scale
        self.ids = nn.Parameter(torch.empty(nodes, dimension)) if id_scale else None
        if self.ids is not None:
            nn.init.normal_(self.ids, std=0.1)

    def forward(self, features, graph, layers):
        projected = self.projector(features)
        if self.ids is not None:
            projected = projected + self.id_scale * self.ids
        return propagate(projected, graph, layers)


def run(args) -> None:
    if args.refresh < 1 or args.steps < 1 or args.steps % args.refresh or args.evaluate_every < 1:
        raise ValueError("positive step budget must end on a graph-refresh boundary")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train, heldout = data_world(args.world)
    matrix = Histories.from_df(train).csr()
    item = np.load(EMBEDDING).astype(np.float32)
    if item.shape[0] != N_ITEMS or not np.isfinite(item).all():
        raise ValueError("invalid item embeddings")
    item /= np.maximum(np.linalg.norm(item, axis=1, keepdims=True), 1e-8)
    full_features = torch.from_numpy(semantic_inputs(matrix, item)).to(device)
    full_graph = normalized_graph(matrix)
    model = SemanticGraph(item.shape[1], args.hidden, args.dimension, N_USERS + N_ITEMS, args.id_scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
    rng = np.random.default_rng(args.seed)
    directory = OUT / args.name / args.world
    directory.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.pop("steps")
    sources = [Path(__file__), Path("src/alpha_model.py"), Path("src/alpha_trial.py"), Path("src/data.py"),
               Path("src/context_cache.py"), Path("src/candidate_expansion.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py")]
    spec = {"config": config, "sources": {str(path): digest(path) for path in sources},
            "embedding_sha256": digest(EMBEDDING), "data_sha256": digest(data_dir() / "train.csv"),
            "torch": torch.__version__, "observed_edges": matrix.nnz,
            "method": "masked graph reconstruction; removed edges also removed from user semantic averages; observed positives excluded from negative pools"}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("changed masked-graph experiment")
    manifest.write_text(json.dumps(spec, indent=2))
    checkpoint = directory / "last.pt"
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start = saved["step"]
    if args.steps < max(start, 1):
        raise ValueError("step budget cannot precede the saved checkpoint")
    if start % args.refresh:
        raise ValueError("resume requires a completed graph-refresh interval")
    results_path = directory / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    best = max((row["hits"] for row in results), default=-1)
    losses = []
    started = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        if (step - 1) % args.refresh == 0:
            observed, target_users, target_items = split_edges(matrix, rng, args.fraction)
            if not len(target_users):
                raise ValueError("masking produced no reconstruction targets")
            graph = normalized_graph(observed)
            features = torch.from_numpy(semantic_inputs(observed, item)).to(device)
        chosen = rng.integers(len(target_users), size=args.batch)
        users, positives = target_users[chosen], target_items[chosen]
        negatives = rng.integers(N_ITEMS, size=args.negatives)
        invalid = matrix[users][:, negatives].toarray().astype(bool)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        vectors = model(features, graph, args.layers)
        loss = sampled_loss(vectors, torch.as_tensor(users, device=device), torch.as_tensor(positives, device=device),
                            torch.as_tensor(negatives, device=device), torch.as_tensor(invalid, device=device), N_USERS, args.temperature)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite reconstruction loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 10 == 0:
            print(json.dumps({"name": args.name, "world": args.world, "step": step,
                              "loss": float(np.mean(losses[-10:])), "seconds": round(time.monotonic() - started)}), flush=True)
        if step % args.evaluate_every == 0 or step == args.steps:
            if args.world == "s0" and heldout is not None:
                result, vectors = evaluate(model, full_features, full_graph, args.layers, matrix, heldout, directory, step)
                results.append(result)
                results_path.write_text(json.dumps(results, indent=2))
                print(json.dumps({"evaluation": args.name, **result}), flush=True)
                if result["hits"] > best:
                    best = result["hits"]
                    torch.save({"model": model.state_dict(), "step": step, "config": vars(args)}, directory / "best.pt")
                    np.save(directory / "best_vectors.npy", vectors)
                    np.save(directory / "best_top100.npy", np.load(directory / f"step{step}_top100.npy"))
            if step % args.refresh == 0:
                partial = checkpoint.with_suffix(".partial.pt")
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                            "rng": rng.bit_generator.state, "config": vars(args)}, partial)
                partial.replace(checkpoint)
    model.eval()
    with torch.no_grad():
        np.save(directory / "final_vectors.npy", model(full_features, full_graph, args.layers).cpu().numpy())
    record = {"steps": args.steps, "best_hits": best, "final_vectors_sha256": digest(directory / "final_vectors.npy"),
              "checkpoint_sha256": digest(checkpoint) if checkpoint.exists() else None,
              "scope": "checkpoint selection on reused s0; no Public improvement implied"}
    (directory / "completion.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="hybrid_mask20")
    parser.add_argument("--world", default="s0")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--id-scale", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--refresh", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--negatives", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--evaluate-every", type=int, default=50)
    run(parser.parse_args())
