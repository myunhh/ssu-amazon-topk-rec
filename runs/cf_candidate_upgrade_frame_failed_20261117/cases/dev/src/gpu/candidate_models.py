from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from src import attn2, train
from src.data import N_USERS, Histories
from src.gpu import factors, inputs, train_frozen, worlds


def atomic_torch(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def fit_epochs(model, history, step_fn, cfg: dict, epochs: int, path: Path,
               identity: dict, users: np.ndarray, separate_views: bool = False,
               stop_after: int | None = None) -> int:
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    rng = np.random.default_rng(cfg["seed"])
    first = 0
    previous = path.with_suffix(".previous.pt")
    resume = path if path.exists() else previous
    if resume.exists():
        saved = torch.load(resume, map_location=device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("checkpoint belongs to a different recipe or observed world")
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        first = saved["epoch"]
        print(json.dumps({"resume": str(path), "epoch": first}), flush=True)
    end = epochs if stop_after is None else min(epochs, stop_after)
    for epoch in range(first + 1, end + 1):
        started = time.monotonic()
        model.train()
        losses = []
        if separate_views:
            for _ in range(cfg["views"]):
                order = rng.permutation(users)
                for start in range(0, len(order), cfg["batch"]):
                    losses.append(step_fn(model, optimizer, history, order[start:start + cfg["batch"]], rng, cfg, device))
        else:
            order = np.concatenate([rng.permutation(users) for _ in range(cfg["views"])])
            for start in range(0, len(order), cfg["batch"]):
                losses.append(step_fn(model, optimizer, history, order[start:start + cfg["batch"]], rng, cfg, device))
        loss = float(np.mean(losses))
        if not np.isfinite(loss):
            raise ValueError(f"nonfinite training loss: {path}")
        previous = path.with_suffix(".previous.pt")
        if path.exists():
            path.replace(previous)
        atomic_torch(path, {"identity": identity, "state": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "epoch": epoch, "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        print(json.dumps({"training": str(path), "epoch": epoch, "epochs": epochs,
                          "loss": loss, "seconds": round(time.monotonic() - started, 2)}), flush=True)
    return max(first, end)


def completed(directory: Path, identity: dict) -> bool:
    receipt = directory / "complete.json"
    if not receipt.exists():
        return False
    saved = json.loads(receipt.read_text())
    if saved["identity"] != identity:
        raise ValueError(f"model recipe changed: {directory}")
    for name, checksum in saved["files"].items():
        if not (directory / name).is_file() or worlds.digest(directory / name) != checksum:
            raise ValueError(f"model artifact changed: {directory / name}")
    return True


def save_base(path: Path, model, cfg: dict, epoch: int) -> None:
    state = model.state_dict()
    buffers = {}
    for name in ("item_feat", "item_tokens"):
        if name in state:
            value = state.pop(name).detach().cpu().numpy()
            buffers[name] = hashlib.sha256(value.tobytes()).hexdigest()
    atomic_torch(path, {"cfg": cfg, "state": state, "epoch": epoch, "external_buffers": buffers})


def finish(directory: Path, identity: dict, paths: list[Path]) -> None:
    factors.atomic_write(directory / "complete.json", json.dumps(
        {"identity": identity, "files": {path.name: worlds.digest(path) for path in paths}}, indent=2))
    for name in ("resume.pt", "resume.previous.pt"):
        (directory / name).unlink(missing_ok=True)


def train_world(world: str, protocol: dict, device: torch.device) -> None:
    observed, _ = worlds.data_world(world)
    provenance = worlds.verify(world)
    history = Histories.from_df(observed)
    users = np.arange(N_USERS)
    root = Path("models") / world
    for seed, template in enumerate(protocol["base_recipes"]):
        cfg = {**template["cfg"], "seed": seed}
        epochs = 7 if world == "test" else template["best_epoch"]
        directory = root / f"base{seed}"
        identity = {"world": provenance, "family": "base", "cfg": cfg, "epochs": epochs}
        if completed(directory, identity):
            continue
        torch.manual_seed(seed)
        model = train.build_model(cfg).to(device)
        fit_epochs(model, history, train.train_step, cfg, epochs, directory / "resume.pt", identity, users)
        save_base(directory / "model.pt", model, cfg, epochs)
        finish(directory, identity, [directory / "model.pt"])
        del model
        train_frozen.release(device)
    features = inputs.features(inputs.TEXT, [inputs.IMAGE])
    for arch, epochs in (("noid", 29), ("mi4", 8)):
        cfg = {**train_frozen.CONFIG, "seed": 0}
        directory = root / arch
        identity = {"world": provenance, "family": arch, "cfg": cfg, "epochs": epochs,
                    "features": protocol["static_sha256"]}
        if completed(directory, identity):
            continue
        torch.manual_seed(0)
        model = train_frozen.build_model(arch, features).to(device)
        fit_epochs(model, history, train.train_step, cfg, epochs, directory / "resume.pt", identity, users,
                   separate_views=True)
        H, E, b, tau = train_frozen.export(model, history, users)
        factors.save_seed(directory / "factors.npz", H, E, b, tau)
        loaded = factors.load_seed(directory / "factors.npz", device)
        top, _, _ = factors.top_hits([loaded], observed, None, k=100)
        np.save(directory / "top100.npy", top)
        finish(directory, identity, [directory / "factors.npz", directory / "top100.npy"])
        del model, loaded, H, E, b, top
        train_frozen.release(device)
    del features, history
    if world != "s3":
        sequences = attn2.Seqs.from_df(observed)
        for seed, template in enumerate(protocol["rt_recipes"]):
            cfg = {**template["cfg"], "seed": seed}
            epochs = template["best_epoch"]
            directory = root / f"rt{seed}"
            identity = {"world": provenance, "family": "rt", "cfg": cfg, "epochs": epochs}
            if completed(directory, identity):
                continue
            torch.manual_seed(seed)
            model = attn2.Attn2Rec(cfg).to(device)
            fit_epochs(model, sequences, attn2.train_step, cfg, epochs, directory / "resume.pt", identity, users)
            atomic_torch(directory / "model.pt", {"cfg": cfg, "state": model.state_dict(), "epoch": epochs})
            finish(directory, identity, [directory / "model.pt"])
            del model
            train_frozen.release(device)
    gc.collect()
