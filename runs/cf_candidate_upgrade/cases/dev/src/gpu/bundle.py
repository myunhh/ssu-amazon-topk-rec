"""Ship the reranker inputs from the Mac to the GPU server as assets of one GitHub release.

Stdlib only; the `gh` CLI does the transfer. Every file travels as
`<relative path with / -> __>.gz` and is extracted at the same relative path; the lock stores sha256 + size of the ORIGINAL file.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

RELEASE = "gpu-stack-v1"
LOCK = Path("src/gpu/stack.lock.json")
BUNDLES = Path("bundles")
BLOCK = 8 * 1024 * 1024
ASSET_LIMIT = 2 * 1024**3  # GitHub release assets must stay below 2GiB

P = Path("runs/leaderboard_push_20261114")
# identical to src.sim_deploy.fpath(world); written out because this module must not import numpy-dependent code
FRAMES = {
    "g1": Path("runs/sim_v1/inner1"),
    "g2": Path("runs/sim_v1/inner2"),
    "g3": Path("runs/sim_v1/inner3"),
    "s0": Path("runs/attn2_v1/frames/s0"),
    "s1": Path("runs/attn2_v1/frames/s1"),
    "s2": Path("runs/attn2_v1/frames/s2"),
    "test": Path("runs/attn2_v1/frames/test"),
}
JOINT = P / "joint_features/rich_temporal_preference"
EXTRA_ROOTS = [P / "fashion/gram_features", P / "fashion/cross_features", P / "launch/features",
               P / "fashion/attention_mi4_id/features_seed0", P / "fashion/attention_noid/features_seed0"]
MAIN = P / "models/root_fixed_rich_temporal_preference_joint97_noid_virtual"
CAT = P / "catboost_virtual/joint101/fashion_d6_it1000_seed0"
MIX = P / "model_blends/cat101_50/rich_temporal_preference_joint97_noid_virtual_cat"
SUBMISSIONS = Path("submissions")


def _stack() -> list[Path]:
    paths: list[Path] = []
    for world, frame in FRAMES.items():
        names = ["X", "user", "item"] + ([] if world == "test" else ["label"])
        paths += [frame / f"{name}.npy" for name in names]
        paths += [JOINT / world / name for name in ("X.npy", "manifest.json")]
        paths += [root / world / name for root in EXTRA_ROOTS for name in ("X.npy", "manifest.json")]
    paths += [Path("runs/sim_v1/test_raw_count0.8_aug123.npy"), Path("runs/sim_v1/test_raw_count0.8_aug12_rt.npy")]
    paths += [MAIN / "validation" / name for name in
              ("seed0.ubj", "seed0_0.npy", "seed0_hits.npy", "seed1_hits.npy", "seed2_hits.npy", "bag_hits.npy", "raw_0.npy")]
    paths += [MAIN / "deployment/manifest.json",
              CAT / "validation/model.cbm", CAT / "validation/raw_it1000.npy",
              MIX / "validation/it1000_cat50_hits.npy", MIX / "deployment/it1000_cat50.npy",
              SUBMISSIONS / "40_blend3_rich_temporal_preference_joint97_noid_virtual_it1000_cat50_countfix0.8_calib0.15_edgecons1.5.csv",
              SUBMISSIONS / "41_rankmain4_rich_temporal_preference_joint97_noid_virtual_cat50_cf08_cal015_edge15.csv"]
    return paths


def _gram() -> list[Path]:
    return [Path("artifacts/item_bge.npy"), Path("artifacts/item_review_val20.npy"), Path("artifacts/item_review_full.npy"),
            *(Path(f"runs/boost_v1/split{j}/item_review.npy") for j in (1, 2)),
            *(Path(f"runs/sim_v1/inner{j}/item_review.npy") for j in (1, 2, 3))]


GROUPS: dict[str, list[Path]] = {"stack": _stack(), "gram": _gram()}


def asset_name(path: Path) -> str:
    """Relative POSIX path with '/' -> '__' plus '.gz'; reversible because no component may contain or border on '__'."""
    if path.is_absolute() or any("__" in part or part.startswith("_") or part.endswith("_") for part in path.parts):
        raise ValueError(f"path cannot be mapped to a release asset: {path}")
    return "__".join(path.parts) + ".gz"


def asset_path(name: str) -> Path:
    if not name.endswith(".gz"):
        raise ValueError(f"not a bundle asset: {name}")
    return Path(*name.removesuffix(".gz").split("__"))


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            sha.update(block)
    return sha.hexdigest()


def gzip_file(source: Path, target: Path) -> int:
    """Level-1 gzip (mtime pinned, so the stream is reproducible) written in 8MB blocks; returns the compressed size."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0) as writer:
        for block in iter(lambda: reader.read(BLOCK), b""):
            writer.write(block)
    return target.stat().st_size


def gunzip_file(source: Path, target: Path) -> tuple[str, int]:
    """Streamed extraction; returns (sha256, bytes) of the extracted content."""
    sha, size = hashlib.sha256(), 0
    with gzip.open(source, "rb") as reader, target.open("wb") as writer:
        for block in iter(lambda: reader.read(BLOCK), b""):
            sha.update(block)
            size += len(block)
            writer.write(block)
    return sha.hexdigest(), size


def partial(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.partial")


def read_lock() -> dict[str, dict[str, dict[str, object]]]:
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def merge_lock(lock: dict, group: str, path: Path, entry: dict[str, object]) -> dict:
    """Copy of lock with one entry set; every other group and path is kept."""
    merged = {name: dict(files) for name, files in lock.items()}
    merged.setdefault(group, {})[path.as_posix()] = entry
    return merged


def write_lock(lock: dict) -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    temporary = partial(LOCK)
    temporary.write_text(json.dumps(lock, indent=2))
    temporary.replace(LOCK)


def can_skip(entry: dict | None, sha256: str, asset: str, assets: set[str]) -> bool:
    """Pack skips a file only when its locked content is unchanged AND the release already holds the asset."""
    return entry is not None and entry["sha256"] == sha256 and asset in assets


def _gh(*args: str) -> subprocess.CompletedProcess:
    done = subprocess.run(["gh", *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"gh {' '.join(args)} failed with exit code {done.returncode}: {done.stderr.strip()}")
    return done


def release_assets() -> set[str]:
    """Names of the assets of the release; the release is created (empty) when it does not exist yet."""
    done = subprocess.run(["gh", "release", "view", RELEASE, "--json", "assets"], capture_output=True, text=True, check=False)
    if done.returncode == 0:
        return {asset["name"] for asset in json.loads(done.stdout)["assets"]}
    if "not found" not in done.stderr.lower():
        raise ValueError(f"gh release view {RELEASE} failed with exit code {done.returncode}: {done.stderr.strip()}")
    _gh("release", "create", RELEASE, "--title", RELEASE, "--notes", "Inputs of the GPU server stack (src/gpu/bundle.py)")
    return set()


def upload(path: Path) -> None:
    _gh("release", "upload", RELEASE, str(path), "--clobber")


def download(asset: str, directory: Path) -> None:
    _gh("release", "download", RELEASE, "--pattern", asset, "--dir", str(directory), "--clobber")
    if not (directory / asset).is_file():
        raise ValueError(f"release {RELEASE} has no asset {asset}")


def _report(**fields: object) -> None:
    print(json.dumps(fields), flush=True)


def pack(group: str) -> int:
    paths = GROUPS[group]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} {group} source files are missing, e.g. {missing[:3]}")
    assets = release_assets()
    for path in paths:
        start = time.monotonic()
        asset, size, sha = asset_name(path), path.stat().st_size, digest(path)
        if can_skip(read_lock().get(group, {}).get(path.as_posix()), sha, asset, assets):
            _report(path=path.as_posix(), bytes=size, gz_bytes=None, seconds=round(time.monotonic() - start, 1), skipped=True)
            continue
        packed = BUNDLES / asset
        gz_bytes = gzip_file(path, packed)
        if gz_bytes >= ASSET_LIMIT:
            raise ValueError(f"{path} compresses to {gz_bytes} bytes, above the release asset limit")
        upload(packed)
        packed.unlink()
        assets.add(asset)
        write_lock(merge_lock(read_lock(), group, path, {"sha256": sha, "bytes": size}))
        _report(path=path.as_posix(), bytes=size, gz_bytes=gz_bytes, seconds=round(time.monotonic() - start, 1), skipped=False)
    return len(paths)


def intact(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]


def locked_files(group: str) -> dict:
    locked = read_lock().get(group, {})
    expected = {path.as_posix() for path in GROUPS[group]}
    missing, extra = expected - locked.keys(), locked.keys() - expected
    if missing or extra:
        raise ValueError(f"incomplete {group} lock: missing {len(missing)}, unexpected {len(extra)}; finish bundle pack first")
    return locked


def fetch(group: str) -> int:
    locked = locked_files(group)
    for name, entry in locked.items():
        start = time.monotonic()
        target = Path(name)
        if intact(target, entry):
            _report(path=name, bytes=entry["bytes"], seconds=round(time.monotonic() - start, 1), skipped=True)
            continue
        asset = asset_name(target)
        download(asset, BUNDLES)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = partial(target)
        try:
            sha, size = gunzip_file(BUNDLES / asset, temporary)
            if (sha, size) != (entry["sha256"], entry["bytes"]):
                raise ValueError(f"{name} extracted to {size} bytes / sha256 {sha}, locked {entry['bytes']} / {entry['sha256']}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        (BUNDLES / asset).unlink()
        _report(path=name, bytes=size, seconds=round(time.monotonic() - start, 1), skipped=False)
    return len(locked)


def verify(group: str) -> int:
    locked = locked_files(group)
    changed = [name for name, entry in locked.items() if not intact(Path(name), entry)]
    if changed:
        raise ValueError(f"{len(changed)} {group} files differ from {LOCK}, e.g. {changed[:3]}")
    return len(locked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pack", "fetch", "verify"])
    parser.add_argument("--group", choices=sorted(GROUPS), required=True)
    args = parser.parse_args()
    count = {"pack": pack, "fetch": fetch, "verify": verify}[args.command](args.group)
    print(json.dumps({"bundle": args.group, "command": args.command, "files": count}), flush=True)
