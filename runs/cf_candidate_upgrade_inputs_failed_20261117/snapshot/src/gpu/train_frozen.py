from __future__ import annotations

import argparse
import gc
import json
import math
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import N_ITEMS, N_USERS, Histories
from src.gpu import inputs, worlds
from src.gpu.factors import (
    ROOT,
    Factors,
    atomic_write,
    load_seed,
    partial,
    save_seed,
    top_hits,
)
from src.models.attention_rec import HistoryAttentionRec
from src.models.multi_interest import MultiInterestRec
from src.train import pad_batch, pick_device, train_step

CONFIG = {"max_len": 64, "mask_ratio": 0.2, "batch": 256, "views": 2,
          "lr": 0.001, "wd": 0.01, "d": 128, "layers": 2, "heads": 4, "dropout": 0.2}
INTERESTS = {"interests": 4, "tau": 0.5}
COSINE = {"warmup_epochs": 1, "min_lr": 1e-5, "ema": 0.999}
PRESETS = {"gpu_noid_s5": ("noid", 29, "const"), "gpu_mi4_s5": ("mi4", 8, "const")}
SOURCES = [Path(path) for path in ("src/gpu/train_frozen.py", "src/gpu/inputs.py", "src/train.py", "src/models/attention_rec.py",
                                   "src/models/multi_interest.py", "src/data.py")]
CHECKPOINT_SKIPPED = ("item_feat", "item_tokens")


@dataclass(frozen=True)
class Recipe:
    arch: str
    epochs: int
    schedule: str


@dataclass(frozen=True)
class Data:
    world: str
    observed: pd.DataFrame
    heldout: pd.DataFrame | None
    history: Histories


def resolve(expert: str, arch: str | None, epochs: int | None, schedule: str | None) -> Recipe:
    if expert in PRESETS:
        for name, given, fixed in zip(("arch", "epochs", "schedule"), (arch, epochs, schedule), PRESETS[expert]):
            if given is not None and given != fixed:
                raise ValueError(f"--{name} {given} conflicts with the {expert} preset ({fixed})")
        return Recipe(*PRESETS[expert])
    if arch is None or epochs is None:
        raise ValueError(f"{expert} needs explicit --arch and --epochs")
    recipe = Recipe(arch, epochs, schedule or "const")
    if recipe.epochs < 1 or (recipe.schedule == "cosine_ema" and recipe.epochs < 2):
        raise ValueError("positive epoch budget required (at least 2 for cosine_ema)")
    return recipe


def build_model(arch: str, features: np.ndarray) -> HistoryAttentionRec:
    """Same constructor sequence (hence torch RNG consumption) as fashion_noid.semantic_model."""
    common = {"d": CONFIG["d"], "n_layers": CONFIG["layers"], "n_heads": CONFIG["heads"], "dropout": CONFIG["dropout"],
              "item_feat": torch.from_numpy(features), "item_tokens": torch.from_numpy(np.load(inputs.CATEGORIES)),
              "use_rating": True, "pos": "none", "max_len": CONFIG["max_len"], "use_id": True}
    if arch == "noid":
        model = HistoryAttentionRec(N_ITEMS, pooling="attention", **common)
    else:
        model = MultiInterestRec(N_ITEMS, num_interests=INTERESTS["interests"], readout="tokens", tau=INTERESTS["tau"],
                                 learn_tau=True, **common)
    model.use_id = arch == "mi4"
    model.item_emb.weight.requires_grad_(model.use_id)
    return model


def learning_rate(step: int, per_epoch: int, total: int) -> float:
    warmup = COSINE["warmup_epochs"] * per_epoch
    if step < warmup:
        return CONFIG["lr"] * step / warmup
    progress = (step - warmup) / (total - 1 - warmup)
    return COSINE["min_lr"] + 0.5 * (CONFIG["lr"] - COSINE["min_lr"]) * (1 + math.cos(math.pi * progress))


class Average:
    """EMA over the trainable parameters, started from the initial weights; `applied` swaps it in temporarily."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.detach().clone() for p in self.params]
        self.decay = decay

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1 - self.decay)

    @contextmanager
    def applied(self):
        live = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, value in zip(self.params, self.shadow):
                p.copy_(value)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, value in zip(self.params, live):
                    p.copy_(value)


@torch.no_grad()
def export(model: HistoryAttentionRec, history: Histories, users: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    """Float32 (H [users, K, d] from the last max_len items, E, b, tau); save_seed does the float16 cast."""
    model.eval()
    device = next(model.parameters()).device
    table = model.item_table()
    vectors = []
    for start in range(0, len(users), CONFIG["batch"]):
        ub = users[start:start + CONFIG["batch"]]
        items, ratings = pad_batch([history.items[u][-CONFIG["max_len"]:] for u in ub],
                                   [history.ratings[u][-CONFIG["max_len"]:] for u in ub])
        h = model.encode(torch.from_numpy(items).to(device), torch.from_numpy(ratings).to(device), table)[0]
        vectors.append((h if h.ndim == 3 else h.unsqueeze(1)).cpu().numpy())
    tau = float(model.tau) if isinstance(model, MultiInterestRec) else None
    return np.concatenate(vectors), table.cpu().numpy(), model.bias.detach().cpu().numpy(), tau


def evaluate(model: HistoryAttentionRec, data: Data, device: torch.device) -> int:
    """Heldout hits@20 of the float16 factors the model would export now; consumes no training RNG."""
    H, E, b, tau = export(model, data.history, np.arange(N_USERS))
    factors = Factors.from_arrays(H.astype(np.float16), E.astype(np.float16), b, tau, device)
    return top_hits([factors], data.observed, data.heldout)[1]


def train_seed(recipe: Recipe, features: np.ndarray, data: Data, seed: int, device: torch.device, eval_every: int
               ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float | None], dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(recipe.arch, features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
    cosine = recipe.schedule == "cosine_ema"
    average = Average(model, COSINE["ema"]) if cosine else None
    per_epoch = CONFIG["views"] * math.ceil(N_USERS / CONFIG["batch"])
    total, step, started = per_epoch * recipe.epochs, 0, time.monotonic()
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        losses = []
        for _ in range(CONFIG["views"]):
            order = rng.permutation(N_USERS)
            for start in range(0, N_USERS, CONFIG["batch"]):
                if cosine:
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate(step, per_epoch, total)
                losses.append(train_step(model, optimizer, data.history, order[start:start + CONFIG["batch"]], rng, CONFIG, device))
                if cosine:
                    average.update()
                step += 1
        record = {"world": data.world, "seed": seed, "epoch": epoch, "loss": float(np.mean(losses)),
                  "seconds": round(time.monotonic() - started), "lr": optimizer.param_groups[0]["lr"]}
        if eval_every and data.heldout is not None and epoch % eval_every == 0:
            with average.applied() if cosine else nullcontext():
                record["hits"] = evaluate(model, data, device)
        print(json.dumps(record), flush=True)
    with average.applied() if cosine else nullcontext():
        arrays = export(model, data.history, np.arange(N_USERS))
        state = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()
                 if key not in CHECKPOINT_SKIPPED}
    return arrays, {"state": state, "epoch": recipe.epochs, "seed": seed}


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def write_method(path: Path, method: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != method:
            raise ValueError(f"{path} holds a different recipe; use a new expert name")
        return
    atomic_write(path, json.dumps(method, indent=2))


def write_receipt(expert: str, world: str, epochs: int, identity: dict, device: torch.device) -> None:
    """Rebuild the world's receipt from every seed file present, hits taken from the saved float16 factors."""
    directory = ROOT / expert / world
    paths = sorted(directory.glob("seed*.npz"), key=lambda path: int(path.stem[4:]))
    seeds = [int(path.stem[4:]) for path in paths]
    loaded = [load_seed(path, device) for path in paths]
    observed, heldout = worlds.data_world(world)
    _, hits, denominator = top_hits(loaded, observed, heldout)
    per_seed = None if heldout is None else {str(seed): top_hits([f], observed, heldout)[1] for seed, f in zip(seeds, loaded)}
    receipt = {"expert": expert, "world": world, "seeds": seeds, "epochs": epochs,
               "method_sha256": worlds.digest(ROOT / expert / "method.json"), "world_identity": identity,
               "files": {path.name: worlds.digest(path) for path in paths}, "hits": hits, "denominator": denominator,
               "per_seed_hits": per_seed,
               "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    atomic_write(directory / "receipt.json", json.dumps(receipt, indent=2))
    print(json.dumps({"receipt": world, "seeds": seeds, "hits": hits, "denominator": denominator}), flush=True)


def train_world(expert: str, recipe: Recipe, features: np.ndarray, world: str, seeds: list[int], device: torch.device,
                eval_every: int) -> None:
    identity = worlds.verify(world)
    directory = ROOT / expert / world
    directory.mkdir(parents=True, exist_ok=True)
    pending = [seed for seed in seeds if not (directory / f"seed{seed}.npz").exists()]
    if pending:
        observed, heldout = worlds.data_world(world)
        history = Histories.from_df(observed)
        if min(map(len, history.items)) < 2:
            raise ValueError("masked reconstruction needs at least two observed items")
        data = Data(world, observed, heldout, history)
    for seed in pending:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        arrays, checkpoint = train_seed(recipe, features, data, seed, device, eval_every)
        temporary = partial(directory / f"seed{seed}.pt")
        torch.save(checkpoint, temporary)
        temporary.replace(directory / f"seed{seed}.pt")
        save_seed(directory / f"seed{seed}.npz", *arrays)
        done = {"world": world, "seed": seed, "saved": f"seed{seed}.npz", "seconds": round(time.monotonic() - started)}
        if device.type == "cuda":
            done["max_memory_allocated"] = torch.cuda.max_memory_allocated(device)
        print(json.dumps(done), flush=True)
        del arrays, checkpoint
        release(device)
    write_receipt(expert, world, recipe.epochs, identity, device)
    release(device)


def run(expert: str, recipe: Recipe, text: Path, images: list[Path], world_names: list[str], seeds: list[int],
        device: torch.device, eval_every: int) -> None:
    paths = [text, *images, inputs.CATEGORIES]
    if any(path.is_absolute() for path in paths):
        raise ValueError("input paths must be relative to the repository root")
    features = inputs.features(text, images)
    config = {**CONFIG, **(INTERESTS if recipe.arch == "mi4" else {}), **(COSINE if recipe.schedule == "cosine_ema" else {})}
    method = {"arch": recipe.arch, "epochs": recipe.epochs, "schedule": recipe.schedule, "text": str(text),
              "images": [str(path) for path in images], "input_sha256": {str(path): worlds.digest(path) for path in paths},
              "config": config, "sources": {str(path): worlds.digest(path) for path in SOURCES}}
    write_method(ROOT / expert / "method.json", method)
    for world in world_names:
        train_world(expert, recipe, features, world, seeds, device, eval_every)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", required=True)
    parser.add_argument("--worlds", nargs="+", required=True, choices=worlds.WORLDS)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--arch", choices=["noid", "mi4"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--schedule", choices=["const", "cosine_ema"])
    parser.add_argument("--text", type=Path, default=inputs.TEXT)
    parser.add_argument("--image", nargs="+", type=Path, default=[inputs.IMAGE])
    parser.add_argument("--eval-every", type=int, default=0)
    args = parser.parse_args()
    if not args.expert.isidentifier() or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or args.eval_every < 0:
        raise ValueError("identifier expert, unique non-negative seeds and non-negative --eval-every required")
    run(args.expert, resolve(args.expert, args.arch, args.epochs, args.schedule), args.text, args.image, args.worlds,
        args.seeds, torch.device(args.device) if args.device else pick_device(), args.eval_every)
