from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.alpha_model import LanguageProjection, normalized_graph, sampled_loss
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir

OUT = Path("runs/leaderboard_push_20261114/alpha")
EMBEDDING = Path("artifacts/item_bge_large_rich.npy")


@torch.no_grad()
def evaluate(model, features, graph, layers, matrix, heldout, directory, step):
    model.eval()
    vectors = model(features, graph, layers)
    top = np.empty((N_USERS, 100), dtype=np.int32)
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        scores = vectors[start:stop] @ vectors[N_USERS:].T
        seen = matrix[start:stop]
        row = torch.as_tensor(np.repeat(np.arange(stop - start), np.diff(seen.indptr)), device=features.device)
        col = torch.as_tensor(seen.indices.astype(np.int64), device=features.device)
        scores[row, col] = -torch.inf
        top[start:stop] = torch.topk(scores, 100, dim=1).indices.cpu().numpy()
    query = keys(np.arange(N_USERS)[:, None], top)
    truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
    correct = membership(truth, query)
    denominator = int(np.minimum(np.bincount(heldout.user_id, minlength=N_USERS), 20).sum())
    result = {"step": step, "hits": int(correct[:, :20].sum()), "denominator": denominator,
              "recall20": float(correct[:, :20].sum() / denominator), "retrieved_true100": int(correct.sum())}
    np.save(directory / f"step{step}_top100.npy", top)
    return result, vectors.cpu().numpy()


def run(args) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train, heldout = data_world(args.world)
    matrix = Histories.from_df(train).csr()
    item = np.load(EMBEDDING).astype(np.float32)
    if not np.isfinite(item).all() or len(item) != N_ITEMS:
        raise ValueError("invalid frozen embedding")
    item /= np.maximum(np.linalg.norm(item, axis=1, keepdims=True), 1e-8)
    degree = np.asarray(matrix.sum(1))
    user = (matrix @ item) / np.maximum(degree, 1)
    features = torch.from_numpy(np.concatenate([user, item])).to(device)
    graph = normalized_graph(matrix)
    model = LanguageProjection(item.shape[1], args.dimension, args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
    directory = OUT / args.name / args.world
    directory.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.pop("steps")
    spec = {"config": config, "observed_rows": len(train), "torch": torch.__version__,
            "features_sha256": digest(EMBEDDING), "train_sha256": digest(data_dir() / "train.csv"),
            "sources": {str(path): digest(path) for path in [Path(__file__), Path("src/alpha_model.py"),
                        Path("src/data.py"), Path("src/context_cache.py"), Path("src/candidate_expansion.py"),
                        Path("src/sim_deploy.py"), Path("src/boost_cv.py")]},
            "reference": "https://github.com/LehengTHU/AlphaRec/blob/master/models/General/AlphaRec.py",
            "adaptations": ["provided frozen BGE-rich embeddings", "shared uniform negative pool with observed positives masked",
                            "CPU sparse propagation with differentiable transfer from/to projector device"]}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("changed AlphaRec-derived experiment")
    manifest.write_text(json.dumps(spec, indent=2))
    start = 0
    checkpoint = directory / "last.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start = saved["step"]
    if args.steps < max(start, 1):
        raise ValueError("step budget must be positive and cannot precede the saved checkpoint")
    results_path = directory / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    best_hits = max((entry["hits"] for entry in results), default=-1)
    users = train.user_id.to_numpy(np.int64)
    items = train.item_id.to_numpy(np.int64)
    started = time.monotonic()
    losses = []
    for step in range(start + 1, args.steps + 1):
        rows = rng.integers(len(train), size=args.batch)
        ub, ib = users[rows], items[rows]
        neg = rng.integers(N_ITEMS, size=args.negatives)
        invalid = matrix[ub][:, neg].toarray().astype(bool)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        vectors = model(features, graph, args.layers)
        loss = sampled_loss(vectors, torch.as_tensor(ub, device=device), torch.as_tensor(ib, device=device),
                            torch.as_tensor(neg, device=device), torch.as_tensor(invalid, device=device), N_USERS, args.temperature)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite contrastive loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 10 == 0:
            print(json.dumps({"name": args.name, "world": args.world, "step": step, "loss": float(np.mean(losses[-10:])),
                              "elapsed": round(time.monotonic() - started)}), flush=True)
        if step % args.evaluate_every == 0 or step == args.steps:
            if heldout is not None and args.world == "s0":
                result, representations = evaluate(model, features, graph, args.layers, matrix, heldout, directory, step)
                results.append(result)
                results_path.write_text(json.dumps(results, indent=2))
                print(json.dumps({"evaluation": args.name, **result}), flush=True)
                if result["hits"] > best_hits:
                    best_hits = result["hits"]
                    torch.save({"model": model.state_dict(), "step": step, "config": vars(args)}, directory / "best.pt")
                    np.save(directory / "best_vectors.npy", representations)
                    np.save(directory / "best_top100.npy", np.load(directory / f"step{step}_top100.npy"))
            temporary = checkpoint.with_suffix(".partial.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
                        "step": step, "config": vars(args)}, temporary)
            temporary.replace(checkpoint)
    with torch.no_grad():
        final_vectors = model(features, graph, args.layers).cpu().numpy()
    np.save(directory / "final_vectors.npy", final_vectors)
    record = {"steps": args.steps, "checkpoint_sha256": digest(checkpoint),
              "final_vectors_sha256": digest(directory / "final_vectors.npy"), "best_hits": best_hits,
              "scope": "s0 selects checkpoint; other worlds use fixed steps; no public result implied"}
    (directory / "completion.json").write_text(json.dumps(record, indent=2))
    del model, optimizer, features, graph
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bge_mlp2_tau015")
    parser.add_argument("--world", default="s0")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--negatives", type=int, default=256)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--evaluate-every", type=int, default=50)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
