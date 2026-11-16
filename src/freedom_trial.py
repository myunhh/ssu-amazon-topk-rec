from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.alpha_model import normalized_graph
from src.alpha_trial import evaluate
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.freedom_model import Freedom, degree_sample, item_graph

OUT = Path("runs/leaderboard_push_20261114/freedom")
TEXT = Path("artifacts/item_bge_large_rich.npy")
IMAGE = Path("artifacts/item_clip.npy")


def multimodal_graph():
    directory = OUT / "item_graph"
    directory.mkdir(parents=True, exist_ok=True)
    target, manifest = directory / "graph.npz", directory / "manifest.json"
    inputs = [TEXT, IMAGE, Path(__file__), Path("src/freedom_model.py")]
    identity = {"neighbors": 10, "image_weight": 0.1, "sources": {str(path): digest(path) for path in inputs}}
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed frozen modality graph")
        return sp.load_npz(target)
    text, image = np.load(TEXT).astype(np.float32), np.load(IMAGE).astype(np.float32)
    if len(text) != N_ITEMS or len(image) != N_ITEMS or not np.isfinite(text).all() or not np.isfinite(image).all():
        raise ValueError("invalid item features")
    graph = 0.9 * item_graph(text, 10) + 0.1 * item_graph(image, 10)
    partial = target.with_suffix(".partial.npz")
    sp.save_npz(partial, graph)
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "sha256": digest(target), "edges": graph.nnz}, indent=2))
    print(json.dumps({"multimodal_graph": str(target), "edges": graph.nnz}), flush=True)
    return graph


def run(args) -> None:
    if args.epochs < 1 or not 0 <= args.dropout < 1 or args.evaluate_every < 1:
        raise ValueError("invalid training budget or dropout")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    item_adj = multimodal_graph()
    if args.prepare_only:
        return
    device = torch.device(args.device)
    train, heldout = data_world(args.world)
    matrix = Histories.from_df(train).csr()
    graph = normalized_graph(matrix)
    text, image = np.load(TEXT).astype(np.float32), np.load(IMAGE).astype(np.float32)
    image[np.linalg.norm(image, axis=1) < 0.99] = 0
    model = Freedom(N_USERS, text, image, item_adj, args.dimension).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    placeholder = torch.empty(0, device=device)
    users = np.repeat(np.arange(N_USERS), np.diff(matrix.indptr))
    items = matrix.indices.astype(np.int64)
    directory = OUT / args.name / args.world
    directory.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path("src/freedom_model.py"), Path("src/alpha_model.py"), Path("src/alpha_trial.py"),
               Path("src/data.py"), Path("src/context_cache.py"), Path("src/candidate_expansion.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py")]
    config = vars(args).copy()
    config.pop("epochs")
    spec = {"config": config, "sources": {str(path): digest(path) for path in sources},
            "train_sha256": digest(data_dir() / "train.csv"), "graph_sha256": digest(OUT / "item_graph" / "graph.npz"),
            "features": {str(path): digest(path) for path in (TEXT, IMAGE)}, "observed_edges": matrix.nnz,
            "torch": torch.__version__, "steps_per_epoch": math.ceil(matrix.nnz / args.batch),
            "reference": "https://github.com/enoche/FREEDOM/blob/master/src/models/freedom.py",
            "adaptations": ["provided frozen BGE and CLIP arrays; feature tables remain frozen", "CPU sparse propagation with MPS dense loss",
                            "missing images use identity image-graph row", "batch size8192 instead of official2048"],
            "evaluation_step_unit": "epoch"}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("changed FREEDOM-derived experiment")
    manifest.write_text(json.dumps(spec, indent=2))
    checkpoint = directory / "last.pt"
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start = saved["epoch"]
    if args.epochs < start:
        raise ValueError("epoch budget precedes saved checkpoint")
    results_path = directory / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    best = max((row["hits"] for row in results), default=-1)
    started = time.monotonic()
    for epoch in range(start + 1, args.epochs + 1):
        masked = normalized_graph(degree_sample(matrix, rng, args.dropout)) if args.dropout else graph
        order = rng.permutation(matrix.nnz)
        losses = []
        for offset in range(0, len(order), args.batch):
            select = order[offset:offset + args.batch]
            ub, positive = users[select], items[select]
            negative = rng.integers(N_ITEMS, size=len(select))
            invalid = np.asarray(matrix[ub, negative]).ravel() > 0
            while invalid.any():
                negative[invalid] = rng.integers(N_ITEMS, size=int(invalid.sum()))
                invalid = np.asarray(matrix[ub, negative]).ravel() > 0
            model.train()
            optimizer.zero_grad(set_to_none=True)
            vectors = model(placeholder, masked, args.layers)
            loss = model.loss(vectors, torch.as_tensor(ub, device=device), torch.as_tensor(positive, device=device),
                              torch.as_tensor(negative, device=device), args.auxiliary)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite BPR loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(json.dumps({"name": args.name, "world": args.world, "epoch": epoch, "loss": float(np.mean(losses)),
                          "seconds": round(time.monotonic() - started)}), flush=True)
        if epoch % args.evaluate_every == 0 or epoch == args.epochs:
            if args.world == "s0" and heldout is not None:
                result, vectors = evaluate(model, placeholder, graph, args.layers, matrix, heldout, directory, epoch)
                results.append(result)
                results_path.write_text(json.dumps(results, indent=2))
                print(json.dumps({"evaluation": args.name, **result}), flush=True)
                if result["hits"] > best:
                    best = result["hits"]
                    torch.save({"model": model.state_dict(), "epoch": epoch, "config": vars(args)}, directory / "best.pt")
                    np.save(directory / "best_vectors.npy", vectors)
                    np.save(directory / "best_top100.npy", np.load(directory / f"step{epoch}_top100.npy"))
            partial = checkpoint.with_suffix(".partial.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
                        "epoch": epoch, "config": vars(args)}, partial)
            partial.replace(checkpoint)
    model.eval()
    with torch.no_grad():
        np.save(directory / "final_vectors.npy", model(placeholder, graph, args.layers).cpu().numpy())
    record = {"epochs": args.epochs, "checkpoint_sha256": digest(checkpoint), "best_hits": best,
              "final_vectors_sha256": digest(directory / "final_vectors.npy"),
              "scope": "s0 selects epochs; other worlds must use fixed epochs; no Public result implied"}
    (directory / "completion.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bge_clip_drop80")
    parser.add_argument("--world", default="s0")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.8)
    parser.add_argument("--auxiliary", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--evaluate-every", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
