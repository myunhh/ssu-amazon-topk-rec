from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from src import sim_deploy as S
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.ensemble import zscore_unseen
from src.fashion_features import EMBEDDING, ROOT, embeddings
from src.models.attention_rec import HistoryAttentionRec
from src.train import score_batches, topk_model, train_step

OUT = ROOT / "attention"
TEXT = Path("artifacts/item_bge_large_rich.npy")
CATEGORIES = Path("artifacts/item_cat_tokens.npy")
NAMES = ["fashion_attention_z", "fashion_attention_rank", "fashion_attention_logit", "fashion_attention_probability"]


def normalized_features() -> np.ndarray:
    image, _ = embeddings()
    text = np.load(TEXT).astype(np.float32)
    if text.ndim != 2 or len(text) != N_ITEMS or not np.isfinite(text).all():
        raise ValueError("invalid frozen text features")
    text /= np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-8)
    return np.concatenate([text, image], axis=1)


def model_from_features(features: np.ndarray) -> HistoryAttentionRec:
    return HistoryAttentionRec(
        N_ITEMS, d=128, n_layers=2, n_heads=4, dropout=0.2, pooling="attention",
        item_feat=torch.from_numpy(features), item_tokens=torch.from_numpy(np.load(CATEGORIES)),
        use_rating=True, pos="none", max_len=64, use_id=True,
    )


def measured_hits(top: np.ndarray, truth) -> tuple[int, int]:
    truth_keys = np.sort(keys(truth.user_id.to_numpy(), truth.item_id.to_numpy()))
    selected = keys(np.arange(N_USERS)[:, None], top[:, :20])
    denominator = int(np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20).sum())
    return int(membership(truth_keys, selected).sum()), denominator


def train(world: str, epochs: int, device: torch.device, seed: int) -> Path:
    directory = OUT / f"seed{seed}" / world
    directory.mkdir(parents=True, exist_ok=True)
    observed, heldout = data_world(world)
    history = Histories.from_df(observed)
    if min(map(len, history.items)) < 2:
        raise ValueError("masked reconstruction needs at least two observed items")
    cfg = {"max_len": 64, "mask_ratio": 0.2, "batch": 256, "views": 2,
           "lr": 0.001, "wd": 0.01, "d": 128, "layers": 2, "heads": 4, "dropout": 0.2}
    sources = [Path(__file__), Path("src/train.py"), Path("src/models/attention_rec.py"),
               Path("src/fashion_features.py"), Path("src/data.py"), Path("src/context_cache.py"),
               Path("src/candidate_expansion.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py")]
    paths = [TEXT, CATEGORIES, EMBEDDING, EMBEDDING.with_suffix(".json"), data_dir() / "train.csv"]
    identity = {"world": world, "seed": seed, "epochs": epochs, "config": cfg, "observed_rows": len(observed),
                "selection": "best reused s0 epoch" if world == "s0" else "fixed final epoch",
                "sources": {str(path): digest(path) for path in sources},
                "inputs": {str(path): digest(path) for path in paths}, "torch": torch.__version__,
                "method": "existing masked-set Transformer with BGE-large-rich and FashionSigLIP item vectors"}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("changed attention experiment")
    manifest.write_text(json.dumps(identity, indent=2))
    completion = directory / "completion.json"
    checkpoint = directory / "selected.pt"
    if completion.exists():
        done = json.loads(completion.read_text())
        if done["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError("changed completed attention model")
        return directory
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model_from_features(normalized_features()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, selected_epoch, results = -1, 0, []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for _ in range(cfg["views"]):
            order = rng.permutation(N_USERS)
            for start in range(0, N_USERS, cfg["batch"]):
                losses.append(train_step(model, optimizer, history, order[start:start + cfg["batch"]], rng, cfg, device))
        record = {"world": world, "epoch": epoch, "loss": float(np.mean(losses)),
                  "seconds": round(time.monotonic() - started)}
        if world == "s0":
            top = topk_model(model, history, np.arange(N_USERS), 64, device)
            hits, denominator = measured_hits(top, heldout)
            record.update(hits=hits, recall=hits / denominator, denominator=denominator)
            choose = hits > best
        else:
            choose = epoch == epochs
        if choose:
            if world == "s0":
                best = record["hits"]
            selected_epoch = epoch
            temporary = checkpoint.with_suffix(".partial.pt")
            torch.save({"model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                        "epoch": epoch, "identity": identity}, temporary)
            temporary.replace(checkpoint)
        results.append(record)
        (directory / "results.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(record), flush=True)
    if any(digest(Path(path)) != checksum for path, checksum in {**identity["sources"], **identity["inputs"]}.items()):
        raise ValueError("attention inputs changed during training")
    completion.write_text(json.dumps({"selected_epoch": selected_epoch, "best_hits": best,
                                     "checkpoint_sha256": digest(checkpoint), "seconds": time.monotonic() - started}, indent=2))
    del model, optimizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return directory


def features(directory: Path, world: str, device: torch.device, seed: int) -> Path:
    checkpoint = directory / "selected.pt"
    receipt = json.loads((directory / "completion.json").read_text())
    if receipt["checkpoint_sha256"] != digest(checkpoint):
        raise ValueError("changed checkpoint")
    spec = json.loads((directory / "manifest.json").read_text())
    for path, checksum in {**spec["inputs"], **spec["sources"]}.items():
        if digest(Path(path)) != checksum:
            raise ValueError("changed trained input")
    output_dir = OUT / f"features_seed{seed}" / world
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    paths = [checkpoint, directory / "manifest.json", directory / "completion.json",
             Path(__file__), Path("src/ensemble.py"), frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "seed": seed, "selected_epoch": receipt["selected_epoch"],
                "inputs": {str(path): digest(path) for path in paths}}
    target, manifest = output_dir / "X.npy", output_dir / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed attention cache")
        return target
    model = model_from_features(normalized_features())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["identity"] != spec or saved["epoch"] != receipt["selected_epoch"]:
        raise ValueError("checkpoint identity mismatch")
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    del saved
    observed, truth = data_world(world)
    history = Histories.from_df(observed)
    matrix = history.csr()
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned candidate rows")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    top = np.empty((N_USERS, 100), dtype=np.int32)
    for ub, logits in score_batches(model, history, np.arange(N_USERS), 64, device):
        score = logits.cpu().numpy()
        seen = matrix[ub]
        row_seen = np.repeat(np.arange(len(ub)), np.diff(seen.indptr))
        score[row_seen, seen.indices] = 0
        standardized = zscore_unseen(score, seen)
        score[row_seen, seen.indices] = -np.inf
        order = np.argsort(-score, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(N_ITEMS), order.shape), axis=1)
        probability = np.exp(score - score.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        sl = slice(bounds[ub[0]], bounds[ub[-1] + 1])
        row, col = users[sl] - ub[0], items[sl]
        output[sl, 0] = standardized[row, col]
        output[sl, 1] = ranks[row, col]
        output[sl, 2] = score[row, col]
        output[sl, 3] = probability[row, col]
        top[ub] = order[:, :100]
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite attention features or seen candidate")
    del output, model
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("attention inputs changed while scoring")
    partial.replace(target)
    np.save(output_dir / "top100.npy", top)
    record = {"identity": identity, "names": NAMES, "sha256": digest(target), "observed_rows": len(observed),
              "top100_sha256": digest(output_dir / "top100.npy")}
    if truth is not None:
        hits, denominator = measured_hits(top, truth)
        record.update(hits=hits, denominator=denominator, recall=hits / denominator)
    manifest.write_text(json.dumps(record, indent=2))
    print(json.dumps({"attention_features": world, "hits": record.get("hits"), "epoch": receipt["selected_epoch"]}), flush=True)
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("positive epoch budget required")
    torch.set_num_threads(2)
    for world in args.worlds:
        features(train(world, args.epochs, torch.device(args.device), args.seed), world, torch.device(args.device), args.seed)
