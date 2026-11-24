from __future__ import annotations

import argparse
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import src.data as data_module
import src.metrics as metrics_module
from src.data import N_ITEMS, N_USERS, Histories, data_dir, split
from src.new_baselines.common import (
    evaluate_predictions,
    file_digest,
    frame_digest,
    validate_frame,
    validate_recommendations,
    validate_users,
    write_json,
)
from src.new_baselines.graph import TGH, ItemKNN
from src.new_baselines.order_rope import OrderConfig, OrderContext, fit_order_rec, load_review_keys
from src.new_baselines.sasrec import SASRecConfig, fit_sasrec

LABELS = {"itemknn": "CF ItemKNN", "tgh1": "TGH-1-BGE", "tgh2": "TGH-2-BGE", "sasrec": "SASRec"}
DEFAULT_MODELS = tuple(LABELS)
ORDER_MODELS = {
    "order_none": ("none", "observed"),
    "order_learned": ("learned", "observed"),
    "order_rope": ("rope", "observed"),
    "order_rope_shuffled": ("rope", "shuffled"),
}
LABELS.update({name: f"User-order {position} ({mode})" for name, (position, mode) in ORDER_MODELS.items()})
TGH_REFERENCE = "https://github.com/haoyuhan1/GraphRec/tree/2db502a1c7b6eb31452ace1cdf40953cd2a0a05e"
SASREC_REFERENCE = "https://github.com/kang205/SASRec/tree/e3738967fddab206d6eeb4fda433e7a7034dd8b1"


def parser() -> argparse.ArgumentParser:
    defaults = SASRecConfig()
    ordering = OrderConfig()
    result = argparse.ArgumentParser(
        description="Explicit local baseline evaluation/export; no downloads, uploads or automatic pipeline changes.",
    )
    result.add_argument("command", choices=("evaluate", "export"))
    result.add_argument("--train", type=Path, default=data_dir() / "train.csv")
    result.add_argument("--users", type=Path, default=data_dir() / "test.csv", help="export users CSV")
    result.add_argument("--out", type=Path, required=True, help="new directory; existing paths are rejected")
    result.add_argument("--models", nargs="+", choices=tuple(LABELS), default=list(DEFAULT_MODELS))
    result.add_argument("--embeddings", type=Path, help="required for TGH: local metadata .npy, row index = item_id")
    result.add_argument("--reviews", type=Path, default=data_dir() / "train_reviews.jsonl", help="local review order for order_* models")
    result.add_argument("--n-users", type=int, default=N_USERS)
    result.add_argument("--n-items", type=int, default=N_ITEMS)
    result.add_argument("--top-k", type=int, default=20)
    result.add_argument("--candidate-k", type=int, default=100)
    result.add_argument("--split", choices=("random", "temporal"), default="random")
    result.add_argument("--fraction", type=float, default=0.2)
    result.add_argument("--split-seed", type=int, default=0)
    result.add_argument("--neighbors", type=int, default=100)
    result.add_argument("--shrink", type=float, default=0.0)
    result.add_argument("--tgh-alpha", type=float, default=0.5)
    result.add_argument("--device", default="cpu", help="neural model device; never silently falls back")
    result.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    result.add_argument("--blocks", type=int, default=defaults.blocks)
    result.add_argument("--heads", type=int, default=defaults.heads)
    result.add_argument("--maxlen", type=int, default=defaults.maxlen)
    result.add_argument("--dropout", type=float, default=defaults.dropout)
    result.add_argument("--epochs", type=int, default=defaults.epochs)
    result.add_argument("--batch-size", type=int, default=defaults.batch_size)
    result.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    result.add_argument("--model-seed", type=int, default=defaults.seed)
    result.add_argument("--order-radius", type=int, default=ordering.radius)
    result.add_argument("--order-own-items", type=int, default=ordering.own_items)
    result.add_argument("--order-neighbor-items", type=int, default=ordering.neighbor_items)
    return result


def source_hashes() -> dict[str, str]:
    paths = [*Path(__file__).parent.glob("*.py"), Path(data_module.__file__), Path(metrics_module.__file__)]
    return {str(path.resolve()): file_digest(path) for path in sorted(paths)}


def load_embeddings(path: Path | None, n_items: int) -> tuple[np.ndarray, dict]:
    if path is None:
        raise ValueError("TGH requires --embeddings; no encoder is downloaded automatically")
    embeddings = np.load(path, mmap_mode="r", allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape[0] != n_items or embeddings.shape[1] < 1:
        raise ValueError(f"embeddings must have {n_items} rows, one per item ID")
    if not np.issubdtype(embeddings.dtype, np.floating) or not np.isfinite(embeddings).all():
        raise ValueError("embeddings must contain finite floating-point values")
    digest = file_digest(path)
    identity = {"path": str(path.resolve()), "sha256": digest, "shape": list(embeddings.shape)}
    receipt = Path(str(path) + ".prepare.json")
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record.get("sha256") != digest or record.get("shape") != list(embeddings.shape):
            raise ValueError("embedding prepare receipt does not match the local array")
        identity["prepare_receipt"] = record
    return embeddings, identity


def run(args: argparse.Namespace) -> dict:
    if args.out.exists():
        raise FileExistsError(f"output already exists; choose a new --out: {args.out}")
    if not 0 < args.fraction < 1 or not 1 <= args.top_k <= args.candidate_k <= args.n_items:
        raise ValueError("require 0 < fraction < 1 and 1 <= top-k <= candidate-k <= n-items")
    if len(set(args.models)) != len(args.models):
        raise ValueError("duplicate model selection")
    if args.neighbors < 1 or not np.isfinite(args.shrink) or args.shrink < 0:
        raise ValueError("invalid ItemKNN neighbors or shrink")
    if not np.isfinite(args.tgh_alpha) or args.tgh_alpha < 0:
        raise ValueError("invalid TGH alpha")
    config = SASRecConfig(
        hidden_dim=args.hidden_dim, blocks=args.blocks, heads=args.heads, maxlen=args.maxlen,
        dropout=args.dropout, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.model_seed,
    )
    order_configs = {
        name: OrderConfig(
            position=ORDER_MODELS[name][0], order_mode=ORDER_MODELS[name][1],
            hidden_dim=args.hidden_dim, blocks=args.blocks, heads=args.heads, dropout=args.dropout,
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            seed=args.model_seed, radius=args.order_radius, own_items=args.order_own_items,
            neighbor_items=args.order_neighbor_items,
        )
        for name in args.models if name in ORDER_MODELS
    }
    source_identity = source_hashes()
    raw_sha256 = file_digest(args.train)
    frame = pd.read_csv(args.train)
    validate_frame(frame, args.n_users, args.n_items)
    if args.command == "evaluate":
        observed, held_out = split(frame, args.split, args.fraction, args.split_seed)
        users = np.arange(args.n_users, dtype=np.int64)
    else:
        observed, held_out = frame, frame.iloc[:0]
        users = pd.read_csv(args.users)["user_id"].to_numpy()
        validate_users(users, args.n_users)
    histories = Histories.from_df(observed, args.n_users)
    if any(args.n_items - len(histories.items[user]) < args.candidate_k for user in users):
        raise ValueError("at least one user has fewer unseen items than candidate-k")
    truth = Histories.from_df(held_out, args.n_users).items if args.command == "evaluate" else None
    if truth is not None and not any(len(items) for items in truth):
        raise ValueError("evaluation has no held-out positives")
    embeddings, embedding_identity = None, None
    if any(name.startswith("tgh") for name in args.models):
        embeddings, embedding_identity = load_embeddings(args.embeddings, args.n_items)
    reviews = load_review_keys(args.reviews, args.n_users, args.n_items) if order_configs else None
    order_contexts = {}
    for order_config in order_configs.values():
        if order_config.order_mode not in order_contexts:
            order_contexts[order_config.order_mode] = OrderContext.from_frame(observed, reviews, order_config)
    manifest = {
        "command": args.command,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "train_sha256": raw_sha256,
        "observed_sha256": frame_digest(observed),
        "held_out_sha256": frame_digest(held_out) if truth is not None else None,
        "observed_rows": len(observed),
        "held_out_rows": len(held_out),
        "users_sha256": file_digest(args.users) if args.command == "export" else None,
        "source_sha256": source_identity,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "torch")},
        "embedding": embedding_identity,
        "sasrec": asdict(config),
        "ordering": {
            "reviews": reviews.identity,
            "models": {name: asdict(value) for name, value in order_configs.items()},
            "contexts": {mode: context.provenance for mode, context in order_contexts.items()},
            "training": "fixed inner observed/supervision split; outer holdout used only by evaluator",
        } if reviews is not None else None,
        "protocol": {
            "split": args.split if truth is not None else "full_train",
            "evaluation": "full catalog, observed items excluded; capped micro recall and macro NDCG",
            "epoch_selection": "fixed before evaluation; held-out labels are not used for fitting/selection",
            "tgh": "BGE adaptation: exact directed rings, unseen-only semantic padding, per-cutoff scaled quotas",
            "cold_users": "observed-only popularity; ties use ascending item_id",
            "tgh_reference": TGH_REFERENCE,
            "sasrec_reference": SASREC_REFERENCE,
        },
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "status.json", {"status": "running"})
    results = {}
    try:
        for name in args.models:
            destination = args.out / name
            destination.mkdir()
            write_json(args.out / "status.json", {"status": "running", "model": name})
            print(json.dumps({"model": name, "stage": "fit"}), flush=True)
            if name == "itemknn":
                model = ItemKNN(histories, args.n_items, args.neighbors, args.shrink)
                candidates = model.recommend(users, args.candidate_k)
                topk = candidates[:, :args.top_k].copy()
            elif name.startswith("tgh"):
                model = TGH(histories, embeddings, int(name[-1]), args.tgh_alpha)
                topk = model.recommend(users, args.top_k)
                candidates = model.recommend(users, args.candidate_k)
            else:
                if name in order_configs:
                    order_config = order_configs[name]
                    model, training = fit_order_rec(observed, reviews, args.n_users, args.n_items, order_config, args.device)
                    candidates = model.recommend(order_contexts[order_config.order_mode], users, args.candidate_k)
                else:
                    model, epochs = fit_sasrec(histories, args.n_items, config, args.device)
                    training = {"epochs": epochs}
                    candidates = model.recommend(histories, users, args.candidate_k)
                write_json(destination / "training.json", training)
                model.save(destination / "model.pt")
                topk = candidates[:, :args.top_k].copy()
            validate_recommendations(topk, users, histories, args.n_items)
            validate_recommendations(candidates, users, histories, args.n_items)
            prediction_path = destination / "predictions.npz"
            np.savez(prediction_path, users=users, topk=topk, candidates=candidates)
            record = {"label": LABELS[name], "predictions_sha256": file_digest(prediction_path)}
            if truth is not None:
                record.update(evaluate_predictions(topk, candidates, truth))
                write_json(destination / "metrics.json", record)
            else:
                csv_path = destination / "submission.csv"
                pd.DataFrame({"user_id": users, "item_id": [" ".join(map(str, row)) for row in topk]}).to_csv(csv_path, index=False)
                record.update({"rows": len(users), "k": args.top_k, "submission_sha256": file_digest(csv_path)})
            results[name] = record
            print(json.dumps({"model": name, **record}), flush=True)
        if source_identity != source_hashes() or raw_sha256 != file_digest(args.train):
            raise RuntimeError("source or training input changed during the run; outputs are not complete")
        if embedding_identity is not None and embedding_identity["sha256"] != file_digest(args.embeddings):
            raise RuntimeError("embedding input changed during the run; outputs are not complete")
        if reviews is not None and reviews.sha256 != file_digest(args.reviews):
            raise RuntimeError("review input changed during the run; outputs are not complete")
        if args.command == "export" and manifest["users_sha256"] != file_digest(args.users):
            raise RuntimeError("test user input changed during the run; outputs are not complete")
        report = {
            "command": args.command,
            "observed_sha256": manifest["observed_sha256"],
            "held_out_sha256": manifest["held_out_sha256"],
            "results": results,
        }
        write_json(args.out / ("comparison.json" if truth is not None else "export.json"), report)
        write_json(args.out / "status.json", {"status": "complete", "models": args.models})
        return report
    except Exception as error:
        write_json(args.out / "status.json", {"status": "failed", "error": str(error)})
        raise


def main() -> None:
    arguments = parser().parse_args()
    run(arguments)


if __name__ == "__main__":
    main()
