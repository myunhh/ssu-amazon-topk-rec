"""Standalone heldout hits of every finished expert under runs/gpu_ladder (either machine).

    python -m src.gpu.report [--baseline gpu_noid_s5] [--seeds 0 1 2]

One JSON row per expert: ensemble hits@20 per evaluated world with the per-seed range (denominator 123,263 on s0/s1/s2)
and, with --baseline, the difference to that expert on the same world.  Without --seeds the numbers are read from the
receipts (all trained seeds).  With --seeds the ensemble of exactly those seeds is recomputed from the factor files, so
experts trained with different seed counts are compared on equal terms; experts lacking one of the seeds are skipped.
"""
from __future__ import annotations

import argparse
import json

import torch

from src.gpu import worlds
from src.gpu.factors import ROOT, load_seed, top_hits
from src.train import pick_device

EVALUATED = [world for world in worlds.WORLDS if world != "test"]


def receipt_hits(expert: str, world: str) -> dict | None:
    path = ROOT / expert / world / "receipt.json"
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    seeds = list(receipt["per_seed_hits"].values())
    return {"hits": receipt["hits"], "seeds": len(seeds), "seed_min": min(seeds), "seed_max": max(seeds)}


def subset_hits(expert: str, world: str, seeds: list[int], device: torch.device) -> dict | None:
    paths = [ROOT / expert / world / f"seed{seed}.npz" for seed in seeds]
    if not all(path.exists() for path in paths):
        return None
    observed, heldout = worlds.data_world(world)
    loaded = [load_seed(path, device) for path in paths]
    single = [top_hits([factors], observed, heldout)[1] for factors in loaded]
    return {"hits": top_hits(loaded, observed, heldout)[1], "seeds": len(seeds), "seed_min": min(single), "seed_max": max(single)}


def run(baseline: str | None, seeds: list[int] | None) -> list[dict]:
    experts = sorted({path.parent.parent.name for path in ROOT.glob("*/*/receipt.json")})
    if baseline is not None and baseline not in experts:
        raise ValueError(f"unknown baseline expert: {baseline}")
    device = pick_device()
    measure = receipt_hits if seeds is None else (lambda expert, world: subset_hits(expert, world, seeds, device))
    table = {expert: {world: entry for world in EVALUATED if (entry := measure(expert, world)) is not None} for expert in experts}
    rows = []
    for expert, found in table.items():
        row = {"expert": expert, **found}
        if baseline is not None:
            for world, entry in found.items():
                if world in table[baseline]:
                    entry["delta"] = entry["hits"] - table[baseline][world]["hits"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline")
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    run(args.baseline, args.seeds)
