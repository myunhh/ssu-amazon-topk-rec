"""Ladder rung E3: partial fine-tune of the FashionSigLIP visual tower under the masked-set recommendation objective.

The NoID expert scores items with E = meta_proj([text | image]) + token_emb(cats). Here the image block is no longer frozen: the
last blocks, final norm and attention pooling of the visual tower (token_cache.Head) are trained over cached intermediate
tokens, warm-started from a finished frozen NoID expert so that step 0 reproduces it. Every step recomputes the image vectors of a
bounded row set A (all masked targets plus observed inputs) with gradients; all other rows come from a stale table that is
refreshed in full periodically.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import N_ITEMS, N_USERS, Histories
from src.gpu import inputs, token_cache, train_frozen, worlds
from src.gpu.factors import ROOT, partial, save_seed
from src.gpu.train_frozen import CONFIG, Average, Data, evaluate
from src.models.attention_rec import HistoryAttentionRec
from src.train import masked_batch, multi_hot, pick_device

SETTINGS = {"lr": 2e-4, "head_lr": 2e-5, "wd": 0.01, "warmup": 200, "ema": 0.999, "refresh": 100, "chunk": 512}
SOURCES = [Path(path) for path in ("src/gpu/train_ft.py", "src/gpu/token_cache.py", "src/gpu/train_frozen.py", "src/gpu/inputs.py",
                                   "src/train.py", "src/models/attention_rec.py", "src/data.py")]
TEXT_DIM, IMAGE_DIM = 1024, 768
PARITY_HITS = 10
VRAM_CHECK_STEP, VRAM_LIMIT = 20, 21 * 1024 ** 3


@dataclass(frozen=True)
class Plan:
    expert: str
    init: str
    epochs: int
    batch: int
    grad_items: int
    eval_every: int
    max_steps: int | None


class Tokens:
    """Cached float16 token sequences: a tensor resident on its device, or a CPU memory map read per request."""

    def __init__(self, data: np.ndarray | torch.Tensor, device: torch.device) -> None:
        self.data, self.device = data, device

    @classmethod
    def load(cls, path: Path, device: torch.device, on_cpu: bool) -> Tokens:
        array = np.load(path, mmap_mode="r")
        if on_cpu:
            return cls(array, device)
        data = torch.empty(array.shape, dtype=torch.float16, device=device)
        for start in range(0, len(array), 1024):
            data[start:start + 1024] = torch.from_numpy(np.ascontiguousarray(array[start:start + 1024])).to(device)
        return cls(data, device)

    def take(self, index: np.ndarray) -> torch.Tensor:
        """Float32 tokens of the given (sorted) items on the device."""
        if isinstance(self.data, torch.Tensor):
            return self.data[torch.from_numpy(index).to(self.device)].float()
        return torch.from_numpy(np.ascontiguousarray(self.data[index])).to(self.device).float()


@dataclass(frozen=True)
class Context:
    plan: Plan
    features: np.ndarray
    tokens: Tokens
    present: torch.Tensor  # float32 [N_ITEMS], 0 for items without an image
    pristine: token_cache.Head
    device: torch.device


def warmup_scale(step: int, warmup: int = SETTINGS["warmup"]) -> float:
    return min(1.0, (step + 1) / warmup)


def precision(device: torch.device, exact: bool = False):
    """Training precision of the head (bfloat16 autocast on CUDA, float32 elsewhere); exact forces float32 everywhere."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" and not exact else nullcontext()


def embed(module: nn.Module, tokens: torch.Tensor, present: torch.Tensor, exact: bool = False) -> torch.Tensor:
    """Float32 unit-norm image vectors of cached tokens; exact zeros (and no gradient) where the image is missing."""
    with precision(tokens.device, exact):
        encoded = token_cache.head(module, tokens)
    return torch.nn.functional.normalize(encoded.float(), dim=1) * present.unsqueeze(1)


@torch.no_grad()
def refresh(module: nn.Module, tokens: Tokens, present: torch.Tensor, exact: bool = False) -> torch.Tensor:
    """Full image table [N_ITEMS, D] under the current head weights, computed in chunks without gradients."""
    chunk = SETTINGS["chunk"]
    return torch.cat([embed(module, tokens.take(np.arange(start, min(start + chunk, N_ITEMS))), present[start:start + chunk], exact)
                      for start in range(0, N_ITEMS, chunk)])


def spliced(module: nn.Module, tokens: Tokens, present: torch.Tensor, stale: torch.Tensor, rows: np.ndarray
            ) -> tuple[torch.Tensor, torch.Tensor]:
    """(stale table with `rows` replaced by freshly computed vectors, the fresh vectors); gradients flow through the fresh rows only."""
    index = torch.from_numpy(rows).to(stale.device)
    fresh = embed(module, tokens.take(rows), present[index])
    return stale.index_copy(0, index, fresh), fresh


def select_rows(targets: list[np.ndarray], items: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted unique items recomputed with gradients: every masked target (a random subset if they exceed the budget),
    topped up to the budget with random observed input items of the batch."""
    wanted = np.unique(np.concatenate(targets))
    if len(wanted) >= budget:
        return np.sort(rng.choice(wanted, budget, replace=False))
    seen = np.setdiff1d(np.unique(items), np.append(wanted, N_ITEMS))
    return np.union1d(wanted, rng.choice(seen, min(budget - len(wanted), len(seen)), replace=False))


def masked_loss(model: HistoryAttentionRec, items: torch.Tensor, ratings: torch.Tensor, targets: list[np.ndarray]) -> torch.Tensor:
    """Full-softmax masked NLL of src.train.train_step: shown items are -inf, mean over each user's targets, then over users."""
    table = model.item_table()
    logits = model.score_encoded(model.encode(items, ratings, table)[0], table)
    shown = torch.zeros(len(items), N_ITEMS + 1, dtype=torch.bool, device=items.device)
    shown.scatter_(1, items, True)
    shown = shown[:, :N_ITEMS]
    target = multi_hot(targets, items.device)
    logp = torch.log_softmax(logits.masked_fill(shown, float("-inf")), dim=1)
    return -(logp.masked_fill(shown, 0.0) * target).sum(1).div(target.sum(1)).mean()


def warm_start(init: str, world: str, seed: int, features: np.ndarray) -> HistoryAttentionRec:
    path = ROOT / init / world / f"seed{seed}.pt"
    if not path.exists():
        raise ValueError(f"warm-start checkpoint missing: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["seed"] != seed:
        raise ValueError(f"{path} holds seed {checkpoint['seed']}")
    model = train_frozen.build_model("noid", features)
    missing, unexpected = model.load_state_dict(checkpoint["state"], strict=False)
    if set(missing) != set(train_frozen.CHECKPOINT_SKIPPED) or unexpected:
        raise ValueError(f"{path} does not fit the NoID model: missing {missing}, unexpected {unexpected}")
    return model


class Tuner:
    """One (world, seed) fine-tune: user model + visual head trained jointly through a stale image table."""

    def __init__(self, ctx: Context, data: Data, seed: int) -> None:
        self.ctx, self.data, self.device, self.seed = ctx, data, ctx.device, seed
        torch.manual_seed(seed)
        self.model = warm_start(ctx.plan.init, data.world, seed, ctx.features).to(self.device)
        self.head = copy.deepcopy(ctx.pristine).to(self.device).eval()
        self.text = torch.from_numpy(ctx.features[:, :TEXT_DIM]).to(self.device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.base = (SETTINGS["lr"], SETTINGS["head_lr"])
        self.optimizer = torch.optim.AdamW([{"params": self.params, "lr": self.base[0]},
                                            {"params": list(self.head.parameters()), "lr": self.base[1]}],
                                           weight_decay=SETTINGS["wd"])
        self.average = Average(nn.ModuleList([self.model, self.head]), SETTINGS["ema"])
        self.steps = 0
        self.refresh()

    def install(self, table: torch.Tensor) -> None:
        self.model.item_feat = torch.cat([self.text, table], dim=1)

    def refresh(self) -> None:
        self.stale = refresh(self.head, self.ctx.tokens, self.ctx.present)
        self.install(self.stale)

    def step(self, users: np.ndarray, rng: np.random.Generator) -> float:
        items, ratings, targets = masked_batch(self.data.history, users, rng, CONFIG["max_len"], CONFIG["mask_ratio"])
        rows = select_rows(targets, items, self.ctx.plan.grad_items, rng)
        for group, base in zip(self.optimizer.param_groups, self.base):
            group["lr"] = base * warmup_scale(self.steps)
        table, fresh = spliced(self.head, self.ctx.tokens, self.ctx.present, self.stale, rows)
        self.install(table)
        loss = masked_loss(self.model, torch.from_numpy(items).to(self.device), torch.from_numpy(ratings).to(self.device), targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*self.params, *self.head.parameters()], 1.0)
        self.optimizer.step()
        self.average.update()
        self.stale[torch.from_numpy(rows).to(self.device)] = fresh.detach()
        self.install(self.stale)
        self.steps += 1
        return loss.item()

    def start_hits(self) -> tuple[int, int]:
        """Heldout hits@20 of the untouched warm start with a float32 image table (the cache/split/warm-start gate) and with the
        table under the training precision (informational); the two coincide, and are computed once, off CUDA."""
        self.install(refresh(self.head, self.ctx.tokens, self.ctx.present, exact=True))
        exact = evaluate(self.model, self.data, self.device)
        self.install(self.stale)
        return exact, evaluate(self.model, self.data, self.device) if self.device.type == "cuda" else exact

    def hits(self) -> int:
        """Heldout hits@20 under the EMA weights with a full refresh under those weights; live state is untouched."""
        with self.average.applied():
            self.install(refresh(self.head, self.ctx.tokens, self.ctx.present))
            try:
                return evaluate(self.model, self.data, self.device)
            finally:
                self.install(self.stale)

    def finish(self) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float | None], dict]:
        with self.average.applied():
            self.install(refresh(self.head, self.ctx.tokens, self.ctx.present))
            arrays = train_frozen.export(self.model, self.data.history, np.arange(N_USERS))
            state = {key: value.detach().to("cpu", copy=True) for key, value in self.model.state_dict().items()
                     if key not in train_frozen.CHECKPOINT_SKIPPED}
            head = {key: value.detach().to("cpu", copy=True) for key, value in self.head.state_dict().items()}
        return arrays, {"state": state, "head": head, "epoch": self.ctx.plan.epochs, "seed": self.seed}


def epoch_batches(rng: np.random.Generator, batch: int):
    for _ in range(CONFIG["views"]):
        order = rng.permutation(N_USERS)
        for start in range(0, N_USERS, batch):
            yield order[start:start + batch]


def train_seed(ctx: Context, data: Data, seed: int, expected: int | None
               ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float | None], dict]:
    plan, device = ctx.plan, ctx.device
    rng = np.random.default_rng(seed)
    tuner = Tuner(ctx, data, seed)
    if expected is not None:
        start_hits, start_hits_train = tuner.start_hits()
        print(json.dumps({"world": data.world, "seed": seed, "step0_hits": start_hits, "step0_hits_train_precision": start_hits_train,
                          "init_hits": expected}), flush=True)
        if abs(start_hits - expected) > PARITY_HITS:
            raise ValueError(f"step-0 hits {start_hits} (float32 table) differ from the {plan.init} expert's {expected} by more than "
                             f"{PARITY_HITS}: wrong token cache, split or warm start")
    started = time.monotonic()
    for epoch in range(1, plan.epochs + 1):
        tuner.model.train()
        tuner.head.eval()
        losses = []
        for users in epoch_batches(rng, plan.batch):
            if plan.max_steps is not None and tuner.steps == plan.max_steps:
                break
            losses.append(tuner.step(users, rng))
            if tuner.steps % SETTINGS["refresh"] == 0:
                tuner.refresh()
            if device.type == "cuda" and tuner.steps == VRAM_CHECK_STEP:
                peak = torch.cuda.max_memory_allocated(device)
                print(json.dumps({"world": data.world, "seed": seed, "step": tuner.steps, "max_memory_allocated": peak}), flush=True)
                if peak > VRAM_LIMIT:
                    raise ValueError(f"peak GPU memory {peak / 1024 ** 3:.1f} GiB exceeds 21 GiB; rerun with --tokens-on-cpu "
                                     "and/or a smaller --grad-items")
        tuner.refresh()
        record = {"world": data.world, "seed": seed, "epoch": epoch, "steps": tuner.steps, "loss": float(np.mean(losses)),
                  "seconds": round(time.monotonic() - started)}
        if plan.eval_every and data.heldout is not None and epoch % plan.eval_every == 0:
            record["hits"] = tuner.hits()
        print(json.dumps(record), flush=True)
        if plan.max_steps is not None and tuner.steps == plan.max_steps:
            break
    return tuner.finish()


def parity_reference(init: str, world: str, seed: int) -> int:
    receipt = json.loads((ROOT / init / world / "receipt.json").read_text())
    if not receipt.get("per_seed_hits") or str(seed) not in receipt["per_seed_hits"]:
        raise ValueError(f"{init}/{world} receipt has no per-seed hits for seed {seed}")
    return receipt["per_seed_hits"][str(seed)]


def train_world(ctx: Context, world: str, seeds: list[int]) -> None:
    plan, device = ctx.plan, ctx.device
    identity = worlds.verify(world)
    directory = ROOT / plan.expert / world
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
        expected = None if data.heldout is None else parity_reference(plan.init, world, seed)
        arrays, checkpoint = train_seed(ctx, data, seed, expected)
        temporary = partial(directory / f"seed{seed}.pt")
        torch.save(checkpoint, temporary)
        temporary.replace(directory / f"seed{seed}.pt")
        save_seed(directory / f"seed{seed}.npz", *arrays)
        done = {"world": world, "seed": seed, "saved": f"seed{seed}.npz", "seconds": round(time.monotonic() - started)}
        if device.type == "cuda":
            done["max_memory_allocated"] = torch.cuda.max_memory_allocated(device)
        print(json.dumps(done), flush=True)
        del arrays, checkpoint
        train_frozen.release(device)
    train_frozen.write_receipt(plan.expert, world, plan.epochs, identity, device)
    train_frozen.release(device)


def run(plan: Plan, world_names: list[str], seeds: list[int], device: torch.device, tokens_on_cpu: bool) -> None:
    paths = [inputs.TEXT, inputs.IMAGE, inputs.CATEGORIES]
    input_sha256 = {str(path): worlds.digest(path) for path in paths}
    init_method_path = ROOT / plan.init / "method.json"
    init_method = json.loads(init_method_path.read_text())
    if (init_method["arch"], init_method["text"], init_method["images"], init_method["input_sha256"]) != (
            "noid", str(inputs.TEXT), [str(inputs.IMAGE)], input_sha256):
        raise ValueError(f"{plan.init} is not a NoID expert over the default text and FashionSigLIP image inputs")
    features = inputs.features(inputs.TEXT, [inputs.IMAGE])
    if features.shape[1] != TEXT_DIM + IMAGE_DIM:
        raise ValueError("unexpected feature width")
    cache, receipt = token_cache.cached()
    model_sha256 = {str(path): worlds.digest(path) for path in token_cache.MODEL_FILES}
    if receipt["identity"]["model_files"] != model_sha256:
        raise ValueError("token cache was built from a different model snapshot")
    method = {"init": {"expert": plan.init, "method_sha256": worlds.digest(init_method_path)}, "arch": "noid",
              "epochs": plan.epochs, "batch": plan.batch, "grad_items": plan.grad_items, "max_steps": plan.max_steps,
              "settings": SETTINGS, "config": {**CONFIG, "batch": plan.batch},
              "token_cache": {"sha256": receipt["sha256"], "split_block": receipt["split_block"], "shape": receipt["shape"]},
              "input_sha256": {**input_sha256, **model_sha256},
              "sources": {str(path): worlds.digest(path) for path in SOURCES}}
    train_frozen.write_method(ROOT / plan.expert / "method.json", method)
    present = torch.ones(N_ITEMS, device=device)
    present[torch.tensor(receipt["missing_items"], dtype=torch.long, device=device)] = 0.0
    visual, _ = token_cache.load_model()
    ctx = Context(plan, features, Tokens.load(cache, device, tokens_on_cpu), present, token_cache.split(visual)[1], device)
    del visual
    for world in world_names:
        train_world(ctx, world, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--worlds", nargs="+", required=True, choices=worlds.WORLDS)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--grad-items", type=int, default=512)
    parser.add_argument("--tokens-on-cpu", action="store_true")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    if not (args.expert.isidentifier() and args.init.isidentifier()) or args.expert == args.init:
        raise ValueError("distinct identifier --expert and --init required")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or args.eval_every < 0:
        raise ValueError("unique non-negative seeds and non-negative --eval-every required")
    if min(args.epochs, args.batch, args.grad_items) < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("positive --epochs, --batch, --grad-items and --max-steps required")
    if args.max_steps is not None and not args.expert.startswith("smoke_"):
        raise ValueError("--max-steps is only allowed for smoke_ experts")
    run(Plan(args.expert, args.init, args.epochs, args.batch, args.grad_items, args.eval_every, args.max_steps), args.worlds,
        args.seeds, torch.device(args.device) if args.device else pick_device(), args.tokens_on_cpu)
